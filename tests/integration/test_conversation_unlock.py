"""T7 integration tests: ConversationRepo unlock helpers + manager reconciliation hook."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from alembic import command
from alembic.config import Config
from venturescope.config import Settings
from venturescope.conversation.graph import CompiledConversationGraph
from venturescope.conversation.manager import ConversationManager
from venturescope.conversation.router_adapter import ConversationRouter
from venturescope.db.engine import SessionLocal
from venturescope.db.models import Conversation, PaywallPayment
from venturescope.db.repositories import ConversationRepo, PaymentRepo
from venturescope.paywall import USDC_DEVNET_MINT
from venturescope.paywall.client import FakeSolanaClient, TxRecord
from venturescope.paywall.service import PaywallService

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MERCHANT_PUBKEY = "7EYnhQoR9YM3N7UoaKRoA44Uy8JeaZV3qyouov87awMs"


@pytest.fixture(scope="module", autouse=True)
def _migrate_to_head() -> None:
    cfg = Config(str(_REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    command.upgrade(cfg, "head")


@pytest.fixture
def settings() -> Settings:
    cluster = "devnet"
    return Settings(
        database_url="postgresql+psycopg://venture:venture@localhost:5432/venturescope",
        solana_cluster=cluster,
        solana_rpc_url=f"https://api.{cluster}.solana.com",
        usdc_mint=USDC_DEVNET_MINT,
        merchant_pubkey=_MERCHANT_PUBKEY,
        paywall_price_usdc=0.01,
        paywall_confirmation="confirmed",
        paywall_intent_ttl_seconds=1800,
    )


@pytest.fixture
def fake_client() -> FakeSolanaClient:
    return FakeSolanaClient()


def _make_conversation() -> uuid.UUID:
    with SessionLocal() as session:
        conv = ConversationRepo.create(session, title="conv-unlock-test")
        session.commit()
        return conv.id


def _delete_conversation(conv_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        obj = session.get(Conversation, conv_id)
        if obj is not None:
            session.delete(obj)
            session.commit()


def _delete_payments_for_conversation(conv_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        rows = session.query(PaywallPayment).filter(PaywallPayment.conversation_id == conv_id).all()
        for row in rows:
            session.delete(row)
        session.commit()


@pytest.fixture
def conversation_id() -> Iterator[uuid.UUID]:
    conv_id = _make_conversation()
    yield conv_id
    _delete_payments_for_conversation(conv_id)
    _delete_conversation(conv_id)


def _service(settings: Settings, fake_client: FakeSolanaClient) -> PaywallService:
    return PaywallService(
        client=fake_client,
        repo=PaymentRepo,
        conv_repo=ConversationRepo,
        settings=settings,
        session_factory=SessionLocal,
    )


def _enqueue_matching_tx(
    fake_client: FakeSolanaClient,
    *,
    reference_pubkey: str,
    amount_atomic: int,
) -> str:
    sig = f"sig-{uuid.uuid4().hex}"
    destination = fake_client.get_associated_token_account(_MERCHANT_PUBKEY, USDC_DEVNET_MINT)
    tx = TxRecord(
        signature=sig,
        slot=1,
        instructions=[
            {
                "program": "spl-token",
                "kind": "transfer",
                "mint": USDC_DEVNET_MINT,
                "destination": destination,
                "amount_atomic": amount_atomic,
            }
        ],
        token_balance_changes=[],
        status="confirmed",
        accounts=[_MERCHANT_PUBKEY, reference_pubkey, destination],
    )
    fake_client.enqueue_tx(reference_pubkey, tx)
    return sig


def _make_manager(paywall_service: Any | None) -> ConversationManager:
    return ConversationManager(
        session_factory=SessionLocal,
        graph=cast(CompiledConversationGraph, object()),
        checkpointer_pool=object(),
        router=cast(ConversationRouter, object()),
        planner_graph=None,
        paywall_service=paywall_service,
    )


def test_is_unlocked_false_for_new_conversation(conversation_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        assert ConversationRepo.is_unlocked(session, conversation_id) is False
        assert ConversationRepo.get_unlock_signature(session, conversation_id) is None


def test_is_unlocked_false_for_unknown_conversation() -> None:
    missing = uuid.uuid4()
    with SessionLocal() as session:
        assert ConversationRepo.is_unlocked(session, missing) is False
        assert ConversationRepo.get_unlock_signature(session, missing) is None


def test_is_unlocked_true_after_confirm(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings, fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)
    sig = _enqueue_matching_tx(
        fake_client,
        reference_pubkey=intent.reference_pubkey,
        amount_atomic=intent.amount_atomic,
    )
    result = service.verify_and_unlock(intent)
    assert result.ok is True

    with SessionLocal() as session:
        assert ConversationRepo.is_unlocked(session, conversation_id) is True
        assert ConversationRepo.get_unlock_signature(session, conversation_id) == sig


def test_manager_load_history_triggers_late_reconciliation(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings, fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)
    _enqueue_matching_tx(
        fake_client,
        reference_pubkey=intent.reference_pubkey,
        amount_atomic=intent.amount_atomic,
    )
    with SessionLocal() as session:
        assert ConversationRepo.is_unlocked(session, conversation_id) is False

    manager = _make_manager(paywall_service=service)
    view = manager.load_history(conversation_id)

    assert view.id == conversation_id
    with SessionLocal() as session:
        assert ConversationRepo.is_unlocked(session, conversation_id) is True


def test_manager_skips_reconciliation_when_already_unlocked(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings, fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)
    _enqueue_matching_tx(
        fake_client,
        reference_pubkey=intent.reference_pubkey,
        amount_atomic=intent.amount_atomic,
    )
    service.verify_and_unlock(intent)
    with SessionLocal() as session:
        assert ConversationRepo.is_unlocked(session, conversation_id) is True

    calls: list[uuid.UUID] = []

    class _SpyService:
        def reconcile_pending_for(self, cid: uuid.UUID) -> list[Any]:
            calls.append(cid)
            return []

    manager = _make_manager(paywall_service=_SpyService())
    view = manager.load_history(conversation_id)

    assert view.id == conversation_id
    assert calls == []


def test_manager_without_paywall_service_is_backward_compatible(
    conversation_id: uuid.UUID,
) -> None:
    manager = _make_manager(paywall_service=None)
    view = manager.load_history(conversation_id)
    assert view.id == conversation_id


def test_manager_reconciliation_swallows_service_errors(
    conversation_id: uuid.UUID,
) -> None:
    class _BoomService:
        def reconcile_pending_for(self, cid: uuid.UUID) -> list[Any]:
            raise RuntimeError("rpc down")

    manager = _make_manager(paywall_service=_BoomService())
    view = manager.load_history(conversation_id)
    assert view.id == conversation_id
