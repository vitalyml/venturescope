from __future__ import annotations

import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from alembic import command
from alembic.config import Config
from venturescope.db.engine import SessionLocal
from venturescope.db.models import Conversation, PaywallPayment
from venturescope.db.repositories import ConversationRepo, PaymentRepo

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def _migrate_to_head() -> None:
    cfg = Config(str(_REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    command.upgrade(cfg, "head")


def _make_conversation() -> uuid.UUID:
    with SessionLocal() as session:
        conv = ConversationRepo.create(session, title="paywall-test")
        session.commit()
        return conv.id


def _delete_conversation(conv_id: uuid.UUID) -> None:
    with SessionLocal() as session:
        obj = session.get(Conversation, conv_id)
        if obj is not None:
            session.delete(obj)
            session.commit()


def _delete_payments_for_reference(reference: str) -> None:
    with SessionLocal() as session:
        payment = PaymentRepo.get_by_reference(session, reference)
        if payment is not None:
            session.delete(payment)
            session.commit()


@pytest.fixture
def conversation_id() -> Iterator[uuid.UUID]:
    conv_id = _make_conversation()
    yield conv_id
    _delete_conversation(conv_id)


def _ref() -> str:
    return f"ref-{uuid.uuid4().hex}"


def test_create_intent_then_read_by_reference(conversation_id: uuid.UUID) -> None:
    reference = _ref()
    with SessionLocal() as session:
        intent = PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=reference,
            merchant_pubkey="merchant-pk",
            usdc_mint="mint-pk",
            amount_atomic=10_000,
            ttl_seconds=1800,
        )
        session.commit()
        intent_id = intent.id

    with SessionLocal() as session:
        fetched = PaymentRepo.get_by_reference(session, reference)
        assert fetched is not None
        assert fetched.id == intent_id
        assert fetched.status == "pending"
        assert fetched.amount_atomic == 10_000
        assert fetched.payment_signature is None
        assert fetched.confirmed_at is None
        assert fetched.expires_at > fetched.created_at

    _delete_payments_for_reference(reference)


def test_unique_reference_pubkey_blocks_duplicate(conversation_id: uuid.UUID) -> None:
    reference = _ref()
    with SessionLocal() as session:
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=reference,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        session.commit()

    with SessionLocal() as session, pytest.raises(IntegrityError):
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=reference,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        session.commit()

    _delete_payments_for_reference(reference)


def test_partial_unique_signature_allows_many_nulls(conversation_id: uuid.UUID) -> None:
    refs = [_ref() for _ in range(3)]
    with SessionLocal() as session:
        for r in refs:
            PaymentRepo.create_intent(
                session,
                conversation_id=conversation_id,
                reference_pubkey=r,
                merchant_pubkey="m",
                usdc_mint="u",
                amount_atomic=1,
                ttl_seconds=60,
            )
        session.commit()

    for r in refs:
        _delete_payments_for_reference(r)


def test_partial_unique_signature_blocks_cross_conversation_replay(
    conversation_id: uuid.UUID,
) -> None:
    other_conv = _make_conversation()
    ref_a = _ref()
    ref_b = _ref()
    signature = f"sig-{uuid.uuid4().hex}"

    try:
        with SessionLocal() as session:
            PaymentRepo.create_intent(
                session,
                conversation_id=conversation_id,
                reference_pubkey=ref_a,
                merchant_pubkey="m",
                usdc_mint="u",
                amount_atomic=1,
                ttl_seconds=60,
            )
            PaymentRepo.create_intent(
                session,
                conversation_id=other_conv,
                reference_pubkey=ref_b,
                merchant_pubkey="m",
                usdc_mint="u",
                amount_atomic=1,
                ttl_seconds=60,
            )
            session.commit()

        with SessionLocal() as session:
            PaymentRepo.mark_confirmed(session, ref_a, signature)
            session.commit()

        with SessionLocal() as session, pytest.raises(IntegrityError):
            PaymentRepo.mark_confirmed(session, ref_b, signature)
            session.commit()
    finally:
        _delete_payments_for_reference(ref_a)
        _delete_payments_for_reference(ref_b)
        _delete_conversation(other_conv)


def test_mark_confirmed_atomic_sets_signature_and_unlocked(
    conversation_id: uuid.UUID,
) -> None:
    reference = _ref()
    signature = f"sig-{uuid.uuid4().hex}"
    with SessionLocal() as session:
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=reference,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=10_000,
            ttl_seconds=60,
        )
        session.commit()

    with SessionLocal() as session:
        confirmed = PaymentRepo.mark_confirmed(session, reference, signature)
        session.commit()
        assert confirmed.status == "confirmed"
        assert confirmed.payment_signature == signature
        assert confirmed.confirmed_at is not None

    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        assert conv.unlocked_at is not None
        assert conv.payment_signature == signature

    _delete_payments_for_reference(reference)


def test_mark_confirmed_is_idempotent(conversation_id: uuid.UUID) -> None:
    reference = _ref()
    signature = f"sig-{uuid.uuid4().hex}"

    with SessionLocal() as session:
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=reference,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        session.commit()

    with SessionLocal() as session:
        first = PaymentRepo.mark_confirmed(session, reference, signature)
        session.commit()
        first_id = first.id
        first_confirmed_at = first.confirmed_at
        first_conv = session.get(Conversation, conversation_id)
        assert first_conv is not None
        first_unlocked_at = first_conv.unlocked_at

    with SessionLocal() as session:
        second = PaymentRepo.mark_confirmed(session, reference, signature)
        session.commit()
        assert second.id == first_id
        assert second.confirmed_at == first_confirmed_at
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        assert conv.unlocked_at == first_unlocked_at
        assert conv.payment_signature == signature

    _delete_payments_for_reference(reference)


def test_mark_confirmed_does_not_overwrite_existing_unlock(
    conversation_id: uuid.UUID,
) -> None:
    ref_first = _ref()
    ref_second = _ref()
    sig_first = f"sig-{uuid.uuid4().hex}"
    sig_second = f"sig-{uuid.uuid4().hex}"

    with SessionLocal() as session:
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=ref_first,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=ref_second,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        session.commit()

    with SessionLocal() as session:
        PaymentRepo.mark_confirmed(session, ref_first, sig_first)
        session.commit()

    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        first_unlocked_at = conv.unlocked_at

    with SessionLocal() as session:
        PaymentRepo.mark_confirmed(session, ref_second, sig_second)
        session.commit()

    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        assert conv.unlocked_at == first_unlocked_at
        assert conv.payment_signature == sig_first

    _delete_payments_for_reference(ref_first)
    _delete_payments_for_reference(ref_second)


def test_on_delete_set_null_keeps_audit_row(conversation_id: uuid.UUID) -> None:
    reference = _ref()
    with SessionLocal() as session:
        intent = PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=reference,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        session.commit()
        intent_id = intent.id

    _delete_conversation(conversation_id)

    with SessionLocal() as session:
        orphan = session.get(PaywallPayment, intent_id)
        assert orphan is not None
        assert orphan.conversation_id is None
        orphan.status = "orphaned"
        session.commit()

    _delete_payments_for_reference(reference)


def test_get_pending_for_conversation_filters(conversation_id: uuid.UUID) -> None:
    ref_pending = _ref()
    ref_confirmed = _ref()

    with SessionLocal() as session:
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=ref_pending,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        PaymentRepo.create_intent(
            session,
            conversation_id=conversation_id,
            reference_pubkey=ref_confirmed,
            merchant_pubkey="m",
            usdc_mint="u",
            amount_atomic=1,
            ttl_seconds=60,
        )
        session.commit()

    with SessionLocal() as session:
        PaymentRepo.mark_confirmed(session, ref_confirmed, f"sig-{uuid.uuid4().hex}")
        session.commit()

    with SessionLocal() as session:
        pending = PaymentRepo.get_pending_for_conversation(session, conversation_id)
        refs = {p.reference_pubkey for p in pending}
        assert ref_pending in refs
        assert ref_confirmed not in refs

    _delete_payments_for_reference(ref_pending)
    _delete_payments_for_reference(ref_confirmed)


def test_mark_confirmed_concurrent_single_unlock(conversation_id: uuid.UUID) -> None:
    refs = [_ref() for _ in range(4)]
    sigs = [f"sig-{uuid.uuid4().hex}" for _ in refs]
    with SessionLocal() as session:
        for r in refs:
            PaymentRepo.create_intent(
                session,
                conversation_id=conversation_id,
                reference_pubkey=r,
                merchant_pubkey="m",
                usdc_mint="u",
                amount_atomic=1,
                ttl_seconds=60,
            )
        session.commit()

    def worker(pair: tuple[str, str]) -> None:
        ref, sig = pair
        with SessionLocal() as session:
            PaymentRepo.mark_confirmed(session, ref, sig)
            session.commit()

    with ThreadPoolExecutor(max_workers=len(refs)) as pool:
        list(pool.map(worker, zip(refs, sigs, strict=True)))

    with SessionLocal() as session:
        conv = session.get(Conversation, conversation_id)
        assert conv is not None
        assert conv.unlocked_at is not None
        assert conv.payment_signature in sigs

    for r in refs:
        _delete_payments_for_reference(r)
