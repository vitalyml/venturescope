from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from alembic import command
from alembic.config import Config
from venturescope.config import Settings
from venturescope.db.engine import SessionLocal
from venturescope.db.models import Conversation, PaywallPayment
from venturescope.db.repositories import ConversationRepo, PaymentRepo
from venturescope.paywall import USDC_DECIMALS, USDC_DEVNET_MINT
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
        conv = ConversationRepo.create(session, title="paywall-service-test")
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


def _service(
    *,
    settings: Settings,
    fake_client: FakeSolanaClient,
    reference_factory: Callable[[], str] | None = None,
) -> PaywallService:
    if reference_factory is None:
        return PaywallService(
            client=fake_client,
            repo=PaymentRepo,
            conv_repo=ConversationRepo,
            settings=settings,
            session_factory=SessionLocal,
        )
    return PaywallService(
        client=fake_client,
        repo=PaymentRepo,
        conv_repo=ConversationRepo,
        settings=settings,
        session_factory=SessionLocal,
        reference_factory=reference_factory,
    )


def _expected_merchant_ata(fake_client: FakeSolanaClient) -> str:
    return fake_client.get_associated_token_account(_MERCHANT_PUBKEY, USDC_DEVNET_MINT)


def _enqueue_matching_tx(
    fake_client: FakeSolanaClient,
    *,
    reference_pubkey: str,
    amount_atomic: int,
    signature: str | None = None,
) -> str:
    sig = signature or f"sig-{uuid.uuid4().hex}"
    destination = _expected_merchant_ata(fake_client)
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


def test_get_or_create_reuses_pending_intent(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings=settings, fake_client=fake_client)

    first = service.get_or_create_pending_intent(conversation_id)
    second = service.get_or_create_pending_intent(conversation_id)

    assert first.id == second.id
    assert first.reference_pubkey == second.reference_pubkey
    assert first.amount_atomic == int(0.01 * (10**USDC_DECIMALS))


def test_get_or_create_mints_new_when_expired(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings=settings, fake_client=fake_client)
    first = service.get_or_create_pending_intent(conversation_id)

    with SessionLocal() as session:
        PaymentRepo.mark_expired(session, first.reference_pubkey)
        session.commit()

    second = service.get_or_create_pending_intent(conversation_id)
    assert second.id != first.id
    assert second.reference_pubkey != first.reference_pubkey


def test_verify_and_unlock_happy_path_sets_unlocked_at(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings=settings, fake_client=fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)
    sig = _enqueue_matching_tx(
        fake_client,
        reference_pubkey=intent.reference_pubkey,
        amount_atomic=intent.amount_atomic,
    )

    result = service.verify_and_unlock(intent)

    assert result.ok is True
    assert result.signature == sig

    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        assert conv.unlocked_at is not None
        assert conv.payment_signature == sig
    assert service.is_unlocked(conversation_id) is True


def test_verify_and_unlock_is_idempotent(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings=settings, fake_client=fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)
    sig = _enqueue_matching_tx(
        fake_client,
        reference_pubkey=intent.reference_pubkey,
        amount_atomic=intent.amount_atomic,
    )

    first = service.verify_and_unlock(intent)
    with SessionLocal() as session:
        conv_after_first = session.get(Conversation, conversation_id)
        assert conv_after_first is not None
        unlocked_at_first = conv_after_first.unlocked_at

    second = service.verify_and_unlock(intent)

    assert first.ok is True
    assert second.ok is True
    assert second.signature == first.signature
    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        assert conv.unlocked_at == unlocked_at_first
        assert conv.payment_signature == sig


def test_reconcile_picks_up_late_payment(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings=settings, fake_client=fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)
    _enqueue_matching_tx(
        fake_client,
        reference_pubkey=intent.reference_pubkey,
        amount_atomic=intent.amount_atomic,
    )

    assert service.is_unlocked(conversation_id) is False

    results = service.reconcile_pending_for(conversation_id)

    assert any(r.ok for r in results)
    assert service.is_unlocked(conversation_id) is True


def test_reference_collision_retried_once(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    other_conv = _make_conversation()
    collided_ref = f"ref-{uuid.uuid4().hex}"
    fresh_ref = f"ref-{uuid.uuid4().hex}"

    try:
        with SessionLocal() as session:
            PaymentRepo.create_intent(
                session,
                conversation_id=other_conv,
                reference_pubkey=collided_ref,
                merchant_pubkey=_MERCHANT_PUBKEY,
                usdc_mint=USDC_DEVNET_MINT,
                amount_atomic=10_000,
                ttl_seconds=1800,
            )
            session.commit()

        refs = iter([collided_ref, fresh_ref])

        def factory() -> str:
            return next(refs)

        service = _service(
            settings=settings,
            fake_client=fake_client,
            reference_factory=factory,
        )

        intent = service.get_or_create_pending_intent(conversation_id)
        assert intent.reference_pubkey == fresh_ref
    finally:
        _delete_payments_for_conversation(other_conv)
        _delete_conversation(other_conv)


def test_build_payment_uri_and_qr(
    settings: Settings,
    fake_client: FakeSolanaClient,
    conversation_id: uuid.UUID,
) -> None:
    service = _service(settings=settings, fake_client=fake_client)
    intent = service.get_or_create_pending_intent(conversation_id)

    uri = service.build_payment_uri(intent)
    assert uri.startswith(f"solana:{_MERCHANT_PUBKEY}?")
    assert f"reference={intent.reference_pubkey}" in uri
    assert "spl-token=" in uri

    png = service.render_qr(intent)
    assert png[:4] == b"\x89PNG"
