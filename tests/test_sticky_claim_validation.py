"""Claim checks must follow each decode call's signature-verification flag.

Building a ``PyJWT`` with signature verification off stores the implied
registered-claim flags as explicit disables. A later ``decode`` or
``decode_complete`` on that same object still verifies the signature when the
call turns signature verification back on, but leaves expiration, not-before,
issued-at, audience, issuer, subject, and token-id checks off.

These tests fail while that behavior is present. They pass once a call that
effectively verifies the signature also runs those checks, unless that call
(or an explicit instance option) turns a given check off.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, cast

import pytest

import jwt
from jwt.api_jwt import PyJWT
from jwt.exceptions import (
    ExpiredSignatureError,
    ImmatureSignatureError,
    InvalidAudienceError,
    InvalidIssuerError,
    InvalidJTIError,
    InvalidSignatureError,
    InvalidSubjectError,
)
from jwt.types import Options

SIGNING_KEY = "a" * 32
OTHER_KEY = "b" * 32
ALGORITHMS = ["HS256"]
AUDIENCE = "this-service"
OTHER_AUDIENCE = "other-service"
ISSUER = "this-issuer"
OTHER_ISSUER = "other-issuer"
SUBJECT = "user-1"
OTHER_SUBJECT = "other-user"


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _claims(**overrides: Any) -> dict[str, Any]:
    claims: dict[str, Any] = {
        "aud": AUDIENCE,
        "iss": ISSUER,
        "sub": SUBJECT,
        "exp": _now() + timedelta(minutes=5),
    }
    claims.update(overrides)
    return claims


def _token(claims: dict[str, Any], key: str = SIGNING_KEY) -> str:
    return PyJWT().encode(claims, key, algorithm="HS256")


def _peek_decoder(extra: Options | None = None) -> PyJWT:
    options: Options = {"verify_signature": False}
    if extra:
        options.update(extra)
    return PyJWT(options=options)


def _verified(
    decoder: PyJWT,
    token: str,
    *,
    complete: bool,
    options: Options | None = None,
    omit_options: bool = False,
    key: str = SIGNING_KEY,
    audience: str | list[str] | None = AUDIENCE,
    issuer: str | None = ISSUER,
    subject: str | None = SUBJECT,
) -> dict[str, Any]:
    """Decode with signature verification in effect and return the claims."""
    call_options: Options | None
    if omit_options:
        call_options = None
    else:
        call_options = {"verify_signature": True}
        if options:
            call_options.update(options)

    if complete:
        decoded = decoder.decode_complete(
            token,
            key,
            algorithms=ALGORITHMS,
            options=call_options,
            audience=audience,
            issuer=issuer,
            subject=subject,
        )
        payload = decoded["payload"]
        assert isinstance(payload, dict)
        return cast(dict[str, Any], payload)

    return decoder.decode(
        token,
        key,
        algorithms=ALGORITHMS,
        options=call_options,
        audience=audience,
        issuer=issuer,
        subject=subject,
    )


def _peek(decoder: PyJWT, token: str, *, complete: bool) -> dict[str, Any]:
    options: Options = {"verify_signature": False}
    if complete:
        decoded = decoder.decode_complete(token, options=options)
        payload = decoded["payload"]
        assert isinstance(payload, dict)
        return cast(dict[str, Any], payload)
    return decoder.decode(token, options=options)


class TestStickyClaimChecks:
    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    @pytest.mark.parametrize(
        ("overrides", "error", "match"),
        [
            (
                {"exp": _now() - timedelta(minutes=5)},
                ExpiredSignatureError,
                "Signature has expired",
            ),
            (
                {"nbf": _now() + timedelta(minutes=5)},
                ImmatureSignatureError,
                r"not yet valid \(nbf\)",
            ),
            (
                {"iat": _now() + timedelta(minutes=5)},
                ImmatureSignatureError,
                r"not yet valid \(iat\)",
            ),
            (
                {"aud": OTHER_AUDIENCE},
                InvalidAudienceError,
                "Audience doesn't match",
            ),
            (
                {"iss": OTHER_ISSUER},
                InvalidIssuerError,
                "Invalid issuer",
            ),
            (
                {"sub": OTHER_SUBJECT},
                InvalidSubjectError,
                "Invalid subject",
            ),
            (
                {"jti": 123},
                InvalidJTIError,
                "JWT ID must be a string",
            ),
        ],
    )
    def test_reenabled_signature_verification_rejects_bad_claims(
        self,
        complete: bool,
        overrides: dict[str, Any],
        error: type[Exception],
        match: str,
    ) -> None:
        decoder = _peek_decoder()
        token = _token(_claims(**overrides))

        peeked = _peek(decoder, token, complete=complete)
        assert peeked["iss"] == overrides.get("iss", ISSUER)

        with pytest.raises(error, match=match):
            _verified(decoder, token, complete=complete)

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_reenabled_signature_verification_accepts_matching_claims(
        self, complete: bool
    ) -> None:
        decoder = _peek_decoder()
        claims = _claims()
        token = _token(claims)

        _peek(decoder, token, complete=complete)
        payload = _verified(decoder, token, complete=complete)

        assert payload["aud"] == AUDIENCE
        assert payload["iss"] == ISSUER
        assert payload["sub"] == SUBJECT

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_reenabled_signature_verification_still_checks_the_signature(
        self, complete: bool
    ) -> None:
        decoder = _peek_decoder()
        forged = _token(_claims(), key=OTHER_KEY)

        _peek(decoder, forged, complete=complete)
        with pytest.raises(
            InvalidSignatureError, match="Signature verification failed"
        ):
            _verified(decoder, forged, complete=complete)

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_omitted_options_use_effective_signature_verification(
        self, complete: bool
    ) -> None:
        # decode_complete treats a missing options argument as signature
        # verification on, even when the instance was built with it off.
        # Claim checks have to follow that effective flag.
        decoder = _peek_decoder()
        forged = _token(_claims(), key=OTHER_KEY)
        foreign = _token(_claims(aud=OTHER_AUDIENCE))

        _peek(decoder, foreign, complete=complete)
        with pytest.raises(InvalidSignatureError):
            _verified(decoder, forged, complete=complete, omit_options=True)
        with pytest.raises(InvalidAudienceError, match="Audience doesn't match"):
            _verified(decoder, foreign, complete=complete, omit_options=True)

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_claim_checks_follow_each_call_rather_than_sticking_on(
        self, complete: bool
    ) -> None:
        decoder = _peek_decoder()
        expired = _token(_claims(exp=_now() - timedelta(minutes=5)))

        _peek(decoder, expired, complete=complete)
        with pytest.raises(ExpiredSignatureError):
            _verified(decoder, expired, complete=complete)
        # A later peek on the same instance must still be able to skip checks.
        assert _peek(decoder, expired, complete=complete)["aud"] == AUDIENCE
        with pytest.raises(ExpiredSignatureError):
            _verified(decoder, expired, complete=complete)

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_call_options_besides_verify_signature_do_not_keep_claims_off(
        self, complete: bool
    ) -> None:
        decoder = _peek_decoder()
        expired = _token(_claims(exp=_now() - timedelta(minutes=5)))

        with pytest.raises(ExpiredSignatureError):
            _verified(
                decoder,
                expired,
                complete=complete,
                options={"verify_signature": True, "require": ["exp", "aud", "iss"]},
            )

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_call_can_disable_one_claim_without_disabling_the_others(
        self, complete: bool
    ) -> None:
        decoder = _peek_decoder()
        token = _token(_claims(exp=_now() - timedelta(minutes=5), aud=OTHER_AUDIENCE))

        with pytest.raises(InvalidAudienceError, match="Audience doesn't match"):
            _verified(
                decoder,
                token,
                complete=complete,
                options={"verify_exp": False},
            )

        with pytest.raises(ExpiredSignatureError, match="Signature has expired"):
            _verified(
                decoder,
                token,
                complete=complete,
                options={"verify_aud": False},
            )

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_explicit_instance_opt_out_survives_reenabled_signature_verification(
        self, complete: bool
    ) -> None:
        # verify_exp=False was passed by the caller, not implied. Turning
        # signature verification back on must not revive that one check, and
        # must still revive the checks the caller did not set.
        decoder = _peek_decoder({"verify_exp": False})
        expired = _token(_claims(exp=_now() - timedelta(minutes=5)))
        foreign = _token(_claims(aud=OTHER_AUDIENCE))

        payload = _verified(decoder, expired, complete=complete)
        assert payload["aud"] == AUDIENCE
        with pytest.raises(InvalidAudienceError, match="Audience doesn't match"):
            _verified(decoder, foreign, complete=complete)

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_explicit_instance_opt_out_can_be_overridden_per_call(
        self, complete: bool
    ) -> None:
        decoder = PyJWT(options={"verify_exp": False})
        expired = _token(_claims(exp=_now() - timedelta(minutes=5)))

        payload = _verified(decoder, expired, complete=complete)
        assert payload["sub"] == SUBJECT
        with pytest.raises(ExpiredSignatureError):
            _verified(
                decoder,
                expired,
                complete=complete,
                options={"verify_exp": True},
            )

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_strict_audience_on_the_instance_applies_once_verification_returns(
        self, complete: bool
    ) -> None:
        listed = [AUDIENCE, OTHER_AUDIENCE]
        token = _token(_claims(aud=listed))

        loose = _peek_decoder()
        assert _verified(loose, token, complete=complete)["aud"] == listed

        strict = _peek_decoder({"strict_aud": True})
        with pytest.raises(
            InvalidAudienceError, match=r"Invalid claim format in token \(strict\)"
        ):
            _verified(strict, token, complete=complete)

    @pytest.mark.parametrize(
        "complete", [False, True], ids=["decode", "decode_complete"]
    )
    def test_expected_audience_and_issuer_are_the_callers(self, complete: bool) -> None:
        decoder = _peek_decoder()
        foreign_audience = _token(_claims(aud=OTHER_AUDIENCE))
        foreign_issuer = _token(_claims(iss=OTHER_ISSUER))

        with pytest.raises(InvalidAudienceError, match="Audience doesn't match"):
            _verified(decoder, foreign_audience, complete=complete)
        with pytest.raises(InvalidIssuerError, match="Invalid issuer"):
            _verified(decoder, foreign_issuer, complete=complete)

        # Each token is authentic for the audience or issuer it actually names.
        assert (
            _verified(
                decoder,
                foreign_audience,
                complete=complete,
                audience=OTHER_AUDIENCE,
            )["aud"]
            == OTHER_AUDIENCE
        )
        assert (
            _verified(
                decoder,
                foreign_issuer,
                complete=complete,
                issuer=OTHER_ISSUER,
            )["iss"]
            == OTHER_ISSUER
        )

    def test_signature_disabled_call_still_skips_claim_checks(self) -> None:
        decoder = _peek_decoder()
        expired = _token(
            _claims(
                exp=_now() - timedelta(minutes=5),
                aud=OTHER_AUDIENCE,
                iss=OTHER_ISSUER,
                sub=OTHER_SUBJECT,
                jti=123,
            )
        )

        payload = decoder.decode(expired, options={"verify_signature": False})
        assert payload["aud"] == OTHER_AUDIENCE
        payload = decoder.decode_complete(expired, options={"verify_signature": False})
        assert payload["payload"]["aud"] == OTHER_AUDIENCE

    def test_module_level_decode_does_not_retain_a_signature_disabled_peek(
        self,
    ) -> None:
        expired = _token(_claims(exp=_now() - timedelta(minutes=5), aud=OTHER_AUDIENCE))

        jwt.decode(expired, options={"verify_signature": False})
        jwt.decode_complete(expired, options={"verify_signature": False})

        with pytest.raises(ExpiredSignatureError):
            jwt.decode(
                expired,
                SIGNING_KEY,
                algorithms=ALGORITHMS,
                audience=AUDIENCE,
                issuer=ISSUER,
                subject=SUBJECT,
            )
        with pytest.raises(ExpiredSignatureError):
            jwt.decode_complete(
                expired,
                SIGNING_KEY,
                algorithms=ALGORITHMS,
                audience=AUDIENCE,
                issuer=ISSUER,
                subject=SUBJECT,
            )
