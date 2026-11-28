"""Server-side default for flat base64 output top logprobs on the native /generate path."""

import pytest

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput


def _request(**kwargs):
    return GenerateReqInput(input_ids=[1, 2, 3], return_logprob=True, **kwargs)


@pytest.fixture
def flat_default():
    with envs.SGLANG_DEFAULT_FLAT_OUTPUT_TOP_LOGPROBS_B64.override(True):
        yield


def test_disabled_without_env():
    obj = _request(top_logprobs_num=20)
    with envs.SGLANG_DEFAULT_FLAT_OUTPUT_TOP_LOGPROBS_B64.override(False):
        obj.apply_default_flat_output_top_logprobs()
    assert not obj.return_flat_raw_output_top_logprobs
    assert not obj.return_flat_raw_top_logprobs_b64


def test_enables_flat_b64_for_top_logprob_requests(flat_default):
    obj = _request(top_logprobs_num=20)
    obj.apply_default_flat_output_top_logprobs()
    assert obj.return_flat_raw_output_top_logprobs
    assert obj.return_flat_raw_top_logprobs_b64
    obj.normalize_batch_and_arguments()  # passes request validation


def test_batched_top_logprobs(flat_default):
    obj = GenerateReqInput(input_ids=[[1, 2], [3, 4]], return_logprob=True, top_logprobs_num=[0, 5])
    obj.apply_default_flat_output_top_logprobs()
    assert obj.return_flat_raw_output_top_logprobs


@pytest.mark.parametrize("kwargs", [dict(top_logprobs_num=0), dict(), dict(top_logprobs_num=20, stream=True)])
def test_leaves_other_requests_nested(flat_default, kwargs):
    obj = _request(**kwargs)
    obj.apply_default_flat_output_top_logprobs()
    assert not obj.return_flat_raw_output_top_logprobs
    assert not obj.return_flat_raw_top_logprobs_b64
