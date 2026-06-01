"""Paywall service facade.

Composes the Solana client, payment verifier, repos, and settings into a
small, transactionally honest API the UI and conversation manager can call
without knowing anything about Solana RPC, QR rendering, or SQL.

Session contract:

* The service does NOT hold a long-lived ``Session``. It takes a
  ``session_factory`` and opens one short-lived session per public DB
  method via ``with self._session_factory() as session:``.
* Repos (``PaymentRepo``, ``ConversationRepo``) are stateless
  ``@staticmethod`` classes; every call passes ``session`` explicitly.
* ``verify_and_unlock`` performs the repo read, the verifier call, and
  the repo write inside a SINGLE session so the unlock is atomic and
  idempotent.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from venturescope.db.models import PaywallPayment
from venturescope.db.repositories import ConversationRepo, PaymentRepo
from venturescope.paywall.client import SolanaClient
from venturescope.paywall.intent import new_reference_pubkey
from venturescope.paywall.qr import render_qr_png
from venturescope.paywall.solana_pay import build_solana_pay_transfer_uri
from venturescope.paywall.verifier import PaymentVerifier, VerificationResult

from .constants import USDC_DECIMALS

if TYPE_CHECKING:
    from venturescope.config import Settings


class SessionFactory(Protocol):
    def __call__(self) -> Session: ...


_DEFAULT_LABEL = "VentureScope"
_DEFAULT_MESSAGE = "Unlock premium charts for this conversation"


class PaywallService:
    def __init__(
        self,
        *,
        client: SolanaClient,
        repo: type[PaymentRepo] | PaymentRepo,
        conv_repo: type[ConversationRepo] | ConversationRepo,
        settings: Settings,
        session_factory: SessionFactory,
        reference_factory: Callable[[], str] = new_reference_pubkey,
    ) -> None:
        self._client = client
        self._repo = repo
        self._conv_repo = conv_repo
        self._settings = settings
        self._session_factory = session_factory
        self._reference_factory = reference_factory

    def usdc_atomic_amount(self) -> int:
        return int(Decimal(str(self._settings.paywall_price_usdc)) * (10**USDC_DECIMALS))

    def get_or_create_pending_intent(self, conversation_id: UUID) -> PaywallPayment:
        with self._session_factory() as session:
            existing = self._repo.get_pending_for_conversation(session, conversation_id)
            if existing:
                return existing[0]

            merchant_pubkey = self._require_merchant_pubkey()
            amount_atomic = self.usdc_atomic_amount()
            ttl_seconds = int(self._settings.paywall_intent_ttl_seconds)

            for attempt in range(2):
                reference_pubkey = self._reference_factory()
                try:
                    intent = self._repo.create_intent(
                        session,
                        conversation_id=conversation_id,
                        reference_pubkey=reference_pubkey,
                        merchant_pubkey=merchant_pubkey,
                        usdc_mint=self._settings.usdc_mint,
                        amount_atomic=amount_atomic,
                        ttl_seconds=ttl_seconds,
                    )
                    session.commit()
                    session.refresh(intent)
                    return intent
                except IntegrityError:
                    session.rollback()
                    if attempt == 1:
                        raise
            raise RuntimeError("unreachable: retry loop exited without returning or raising")

    def build_payment_uri(self, intent: PaywallPayment) -> str:
        amount_usdc = Decimal(intent.amount_atomic) / (Decimal(10) ** USDC_DECIMALS)
        return build_solana_pay_transfer_uri(
            recipient_pubkey=intent.merchant_pubkey,
            amount_usdc=amount_usdc,
            reference_pubkey=intent.reference_pubkey,
            label=_DEFAULT_LABEL,
            message=_DEFAULT_MESSAGE,
            spl_token=intent.usdc_mint,
        )

    def render_qr(self, intent: PaywallPayment) -> bytes:
        return render_qr_png(self.build_payment_uri(intent))

    def is_unlocked(self, conversation_id: UUID) -> bool:
        with self._session_factory() as session:
            conversation = self._conv_repo.get(session, conversation_id)
            return conversation is not None and conversation.unlocked_at is not None

    def verify_and_unlock(self, intent: PaywallPayment) -> VerificationResult:
        reference_pubkey = intent.reference_pubkey
        expected_amount = intent.amount_atomic
        verifier = self._build_verifier()

        with self._session_factory() as session:
            payment = self._repo.get_by_reference(session, reference_pubkey)
            if payment is None:
                return VerificationResult(ok=False, signature=None, rejection_reason="no_intent")
            if payment.status == "confirmed" and payment.payment_signature is not None:
                return VerificationResult(
                    ok=True, signature=payment.payment_signature, rejection_reason=None
                )

            result = verifier.verify(reference_pubkey, expected_amount)
            if not result.ok or result.signature is None:
                return result

            self._repo.mark_confirmed(session, reference_pubkey, result.signature)
            session.commit()
            return result

    def reconcile_pending_for(self, conversation_id: UUID) -> list[VerificationResult]:
        with self._session_factory() as session:
            pending = self._repo.get_pending_for_conversation(session, conversation_id)
            detached = [
                _DetachedIntent(
                    reference_pubkey=p.reference_pubkey,
                    amount_atomic=p.amount_atomic,
                )
                for p in pending
            ]

        results: list[VerificationResult] = []
        for snapshot in detached:
            results.append(self._verify_snapshot(snapshot))
        return results

    def _verify_snapshot(self, snapshot: _DetachedIntent) -> VerificationResult:
        verifier = self._build_verifier()
        with self._session_factory() as session:
            payment = self._repo.get_by_reference(session, snapshot.reference_pubkey)
            if payment is None:
                return VerificationResult(ok=False, signature=None, rejection_reason="no_intent")
            if payment.status == "confirmed" and payment.payment_signature is not None:
                return VerificationResult(
                    ok=True, signature=payment.payment_signature, rejection_reason=None
                )

            result = verifier.verify(snapshot.reference_pubkey, snapshot.amount_atomic)
            if not result.ok or result.signature is None:
                return result

            self._repo.mark_confirmed(session, snapshot.reference_pubkey, result.signature)
            session.commit()
            return result

    def _build_verifier(self) -> PaymentVerifier:
        return PaymentVerifier(
            client=self._client,
            expected_merchant_pubkey=self._require_merchant_pubkey(),
            expected_usdc_mint=self._settings.usdc_mint,
            confirmation=self._settings.paywall_confirmation,
        )

    def _require_merchant_pubkey(self) -> str:
        merchant_pubkey = self._settings.merchant_pubkey
        if merchant_pubkey is None or merchant_pubkey == "":
            raise RuntimeError(
                "VENTURESCOPE_MERCHANT_PUBKEY must be set before issuing paywall intents."
            )
        return merchant_pubkey


class _DetachedIntent:
    __slots__ = ("reference_pubkey", "amount_atomic")

    def __init__(self, *, reference_pubkey: str, amount_atomic: int) -> None:
        self.reference_pubkey = reference_pubkey
        self.amount_atomic = amount_atomic


__all__ = ["PaywallService", "SessionFactory"]
