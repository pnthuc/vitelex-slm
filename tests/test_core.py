"""End-to-end Unit & Integration Tests for ViTelex-SLM Clean Pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_teacher_dataset import (
    export_training_splits,
    filter_eval_leakage,
    is_valid_teacher_pair,
)
from src.candidate_generator import Candidate, VietnameseCandidateGenerator
from src.cascade import CorpusBigramScorer, ViTelexCascade
from src.evaluate import compute_metrics
from src.qwerty_noise import qwerty_distance, weighted_telex_distance
from src.stage2_slm import Stage2Output, format_stage2_prompt, is_plausible_stage2_rewrite
from src.teacher_client import AllKeysExhaustedError, MultiKeyLLMClient, parse_json_array_response
from src.telex_engine import compose_telex, decompose_to_telex
from src.vietnamese_phonology import is_valid_vietnamese_syllable


class TestCorePhonologyAndCandidates(unittest.TestCase):
    def test_telex_and_qwerty_physics(self) -> None:
        self.assertEqual(compose_telex("bof"), "bò")
        self.assertEqual(compose_telex("dduowcj"), "được")
        self.assertIn("bof", decompose_to_telex("bò"))
        self.assertAlmostEqual(qwerty_distance("f", "d"), 1.0, places=2)
        self.assertLess(weighted_telex_distance("bod", "bof"), weighted_telex_distance("bod", "boj"))
        self.assertTrue(is_valid_vietnamese_syllable("nghiêng"))
        self.assertFalse(is_valid_vietnamese_syllable("bod"))

    def test_candidate_generator_and_code_switch_protection(self) -> None:
        gen = VietnameseCandidateGenerator()
        cands_bod = [c.text for c in gen.generate("bod", mode="preserve")[:5]]
        self.assertIn("bò", cands_bod)
        # Code-switching English tokens stay protected
        cands_push = gen.generate("push", mode="preserve")
        self.assertEqual(len(cands_push), 1)
        self.assertEqual(cands_push[0].channel, "protected")

    def test_v2_14_error_noise_simulators(self) -> None:
        import random
        from src.qwerty_noise import (
            corrupt_for_stage2_v2,
            inject_compound_teencode_formal,
            simulate_ime_english_corruption,
            simulate_key_insertion,
            simulate_rhyme_coda_error,
            simulate_word_boundary_error,
        )
        from src.stage2_slm import is_plausible_stage2_rewrite

        rng = random.Random(7)
        ins, _ = simulate_key_insertion("không", rng)
        self.assertGreater(len(ins), len("không"))

        ime_en, st_en = simulate_ime_english_corruption("Windows", rng)
        self.assertEqual(st_en, "ime_english_mangle")
        self.assertNotEqual(ime_en, "Windows")

        coda, st_rc = simulate_rhyme_coda_error("quang", rng)
        self.assertEqual(st_rc, "regional_rhyme_coda")
        self.assertNotEqual(coda, "quang")

        glued, st_g = simulate_word_boundary_error(["đi", "học", "ngay"], rng, force_kind="glue")
        self.assertEqual(st_g, "word_glue")
        self.assertEqual(len(glued), 2)
        self.assertTrue(is_plausible_stage2_rewrite(" ".join(glued), "đi học ngay", mode="formal"))

        split_t, st_s = simulate_word_boundary_error(["được", "rồi"], rng, force_kind="split")
        self.assertEqual(st_s, "word_split")
        self.assertEqual(len(split_t), 3)
        self.assertTrue(is_plausible_stage2_rewrite(" ".join(split_t), "được rồi", mode="formal"))

        tc_s, ok_tc = inject_compound_teencode_formal("sinh viên đại học không biết", rng)
        self.assertTrue(ok_tc)
        self.assertNotEqual(tc_s, "sinh viên đại học không biết")

        noisy, _ = corrupt_for_stage2_v2("Tôi cài Windows và fix bug rất nhanh", mode="formal", rng=rng, force_profile="ime_english")
        self.assertNotEqual(noisy, "Tôi cài Windows và fix bug rất nhanh")
        self.assertTrue(is_plausible_stage2_rewrite(noisy, "Tôi cài Windows và fix bug rất nhanh", mode="casual"))


class TestFITAILLMClient(unittest.TestCase):
    def test_custom_ua_rotation_and_budget_retirement(self) -> None:
        seen_headers: List[Dict[str, str]] = []
        calls_by_auth: Dict[str, int] = {}

        def fake_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], _timeout: float) -> Tuple[int, str]:
            seen_headers.append(dict(headers))
            auth = headers["Authorization"]
            calls_by_auth[auth] = calls_by_auth.get(auth, 0) + 1
            if auth == "Bearer k1_real":
                return 429, '{"error": {"message": "Budget has been exceeded for today"}}'
            if auth == "Bearer k2_real":
                return 422, '{"error": {"message": "Key over 5h budget"}}'
            return 200, json.dumps({"choices": [{"message": {"content": '[{"id": 0, "casual": "ăn phở bò", "formal": "ăn phở bò"}]'}}]})

        client = MultiKeyLLMClient(
            api_keys=["k1_real", "k2_real", "k3_real"],
            user_agent="ViTelex-Test/1.0",
            max_concurrent_per_key=2,
            transport_fn=fake_transport,
        )
        content, _lat, _usage = client.chat_completion([{"role": "user", "content": "hi"}])
        parsed = parse_json_array_response(content)
        self.assertEqual(parsed[0]["casual"], "ăn phở bò")

        # Verify custom User-Agent was attached on every request
        self.assertTrue(all(h.get("User-Agent") == "ViTelex-Test/1.0" for h in seen_headers))
        # Verify k1 & k2 were retired on budget errors while k3 stayed active
        st = {s["key_id"]: s for s in client.stats()}
        self.assertFalse(st["key_1"]["available"])
        self.assertEqual(st["key_1"]["exhausted_reason"], "daily_or_weekly_budget_exceeded")
        self.assertFalse(st["key_2"]["available"])
        self.assertEqual(st["key_2"]["exhausted_reason"], "5h_window_budget_exceeded")
        self.assertTrue(st["key_3"]["available"])
        self.assertEqual(st["key_3"]["requests_ok"], 1)

    def test_all_keys_exhausted_raises_cleanly(self) -> None:
        def always_budget_err(_u, _h, _p, _t):
            return 429, "Budget has been exceeded"

        client = MultiKeyLLMClient(api_keys=["k1_real", "k2_real"], transport_fn=always_budget_err)
        with self.assertRaises(AllKeysExhaustedError):
            client.chat_completion([{"role": "user", "content": "test"}])


class TestDistillationLeakageAndCascade(unittest.TestCase):
    def test_leakage_filter_and_teacher_validator(self) -> None:
        excluded = ["hôm nay đi ăn phở bò với bạn bè"]
        pool = [
            "hôm nay đi ăn phở bò với bạn bè",           # exact dup
            "hom nay di an pho bo voi ban be",           # ascii dup
            "hôm nay đi ăn phở bò với bạn bè ở trường",  # high 4-gram overlap
            "sinh viên trường đại học khoa học tự nhiên",
        ]
        kept, n_rm = filter_eval_leakage(pool, excluded)
        self.assertEqual(n_rm, 3)
        self.assertEqual(kept, ["sinh viên trường đại học khoa học tự nhiên"])

        self.assertTrue(is_valid_teacher_pair("hnay t an phor bod", "hnay t ăn phở bò", "hôm nay tôi ăn phở bò"))
        self.assertFalse(is_valid_teacher_pair("hnay t an pho bo ko", "hnay t an pho bo ko", "Hôm nay tôi ăn phở bò không"))
        self.assertFalse(is_valid_teacher_pair("t ko đi", "Xin lỗi, tôi không thể hỗ trợ câu này", "tôi không đi"))
        self.assertFalse(is_valid_teacher_pair("ăn phở", "ăn phở bò ngon lắm luôn bạn ơi chiều nay đi nhé", "ăn phở"))

    def test_export_training_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            raw_p = d / "teacher_raw.jsonl"
            sample_rows = [
                {"id": f"s{i}", "raw": "hnay t an phor bod", "casual": "hnay t ăn phở bò", "formal": "hôm nay tôi ăn phở bò"}
                for i in range(10)
            ]
            raw_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n", encoding="utf-8")
            counts = export_training_splits(raw_p, d, dev_ratio=0.2, seed=42)
            self.assertEqual(counts["distilled_total"], 10)
            self.assertGreater(counts["stage1_train"], 0)
            self.assertGreater(counts["stage2_train"], 0)

    def test_cascade_fast_vs_slow_routing_and_stage2_guards(self) -> None:
        class _LowConfScorer:
            def decode(self, words, cand_lists):
                return [c[0] for c in cand_lists], [0.30] * len(words), [0.8] * len(words)

        class _HighConfScorer:
            def decode(self, words, cand_lists):
                return [c[0] for c in cand_lists], [0.95] * len(words), [0.05] * len(words)

        class _StubStage2:
            def __init__(self) -> None:
                self.calls = 0

            def correct(self, text: str, mode: str = "casual") -> Stage2Output:
                self.calls += 1
                return Stage2Output(text=f"[{mode}] {text}", latency_ms=12.0, used_pld=True)

        s2 = _StubStage2()
        # High confidence -> Fast Path ONLY (Stage 2 not invoked!)
        c_fast = ViTelexCascade(stage1_scorer=_HighConfScorer(), stage2_slm=s2, cascade_tau=0.72)
        res_fast = c_fast.normalize("hôm nay trời đẹp", mode="casual")
        self.assertFalse(res_fast.used_slow_path)
        self.assertEqual(s2.calls, 0)

        # Low confidence -> Escalates to Stage 2 Slow Path!
        c_slow = ViTelexCascade(stage1_scorer=_LowConfScorer(), stage2_slm=s2, cascade_tau=0.72)
        res_slow = c_slow.normalize("hom nay troi dep", mode="formal")
        self.assertTrue(res_slow.used_slow_path)
        self.assertEqual(s2.calls, 1)
        self.assertTrue(res_slow.normalized.startswith("[formal]"))

        # Stage 2 prompt formatting & plausibility check
        self.assertEqual(format_stage2_prompt("t ko bt", mode="formal", arch="seq2seq"), "<formal> t ko bt")
        self.assertTrue(is_plausible_stage2_rewrite("t ăn phở bod", "t ăn phở bò", mode="casual"))
        self.assertFalse(is_plausible_stage2_rewrite("ăn phở", "một hai ba bốn năm sáu bảy tám chín mười", mode="casual"))

        # CorpusBigramScorer learns strictly from training corpus (zero hardcoded bigrams)
        empty_s = CorpusBigramScorer()
        self.assertEqual(empty_s.bigrams, {})
        corp_s = CorpusBigramScorer.from_corpus(["phở bò nóng", "ăn phở bò"], min_count=2)
        self.assertIn(("phở", "bò"), corp_s.bigrams)

    def test_metrics_sanity(self) -> None:
        m = compute_metrics(["ăn phở bod"], ["ăn phở bò"], ["ăn phở bò"], [5.0])
        self.assertAlmostEqual(m.f05, 1.0)
        self.assertAlmostEqual(m.over_correction_rate, 0.0)


class TestStage1PyTorchAndONNX(unittest.TestCase):
    def test_soft_masked_and_dual_head_forward_backward(self) -> None:
        try:
            import torch
            from transformers import BertConfig
        except ImportError:
            self.skipTest("torch/transformers not installed")

        from src.soft_masked_restorer import build_stage1_model_class

        cls = build_stage1_model_class()
        tiny_cfg = BertConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=64,
        )

        ids = torch.randint(1, 100, (2, 10), dtype=torch.long)
        mask = torch.ones((2, 10), dtype=torch.long)
        widx = torch.tensor([[1, 3, 5, 7], [1, 2, 4, 6]], dtype=torch.long)
        syl_lbl = torch.tensor([[0, 5, 12, -100], [1, 0, 8, 3]], dtype=torch.long)
        det_lbl = torch.tensor([[0.0, 1.0, 1.0, -1.0], [1.0, 0.0, 1.0, 1.0]], dtype=torch.float32)

        for arch in ("soft_masked", "dual_head"):
            model = cls(
                backbone_name="tiny-bert",
                vocab_size=50,
                architecture=arch,
                mask_token_id=4,
                from_scratch_config=tiny_cfg,
            )
            out = model(ids, mask, widx, syl_lbl, det_lbl)
            self.assertEqual(tuple(out["syllable_logits"].shape), (2, 4, 50))
            self.assertEqual(tuple(out["det_probs"].shape), (2, 4))
            self.assertTrue(torch.isfinite(out["loss"]).item())
            out["loss"].backward()
            if arch == "soft_masked":
                self.assertIsNotNone(model.detector_proj.weight.grad)

    def test_soft_masked_onnx_export_parity(self) -> None:
        try:
            import numpy as np
            import onnx  # noqa: F401
            import onnxruntime as ort
            import torch
            from transformers import BertConfig
        except ImportError:
            self.skipTest("onnx/onnxruntime/torch/transformers not all installed")

        from src.soft_masked_restorer import build_stage1_model_class

        cls = build_stage1_model_class()
        tiny_cfg = BertConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        ids = torch.randint(1, 100, (1, 10), dtype=torch.long)
        mask = torch.ones((1, 10), dtype=torch.long)
        widx = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)
        sm_model = cls(
            backbone_name="tiny-bert",
            vocab_size=50,
            architecture="soft_masked",
            mask_token_id=4,
            from_scratch_config=tiny_cfg,
        ).eval()

        class _Wrap(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, a, b, c):
                return self.inner.forward_logits(a, b, c)

        with tempfile.TemporaryDirectory() as tmp:
            onnx_p = Path(tmp) / "soft_masked.onnx"
            torch.onnx.export(
                _Wrap(sm_model),
                (ids, mask, widx),
                str(onnx_p),
                input_names=["input_ids", "attention_mask", "word_indices"],
                output_names=["syllable_logits", "det_logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "word_indices": {0: "batch", 1: "words"},
                },
                opset_version=14,
                dynamo=False,
            )
            with torch.no_grad():
                pt_syl, pt_det = sm_model.forward_logits(ids, mask, widx)
            sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
            ort_syl, ort_det = sess.run(
                None,
                {
                    "input_ids": ids.numpy().astype(np.int64),
                    "attention_mask": mask.numpy().astype(np.int64),
                    "word_indices": widx.numpy().astype(np.int64),
                },
            )
            self.assertTrue(np.allclose(pt_syl.numpy(), ort_syl, atol=1e-4))
            self.assertTrue(np.allclose(pt_det.numpy(), ort_det, atol=1e-4))


class TestDemoServerAPI(unittest.TestCase):
    def test_health_and_normalize_endpoints(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi/httpx not installed")

        from demo.server import create_app

        client = TestClient(create_app(load_onnx=False, enable_local_stage2=True))
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        h_json = h.json()
        self.assertEqual(h_json["status"], "ok")
        self.assertIsInstance(h_json["stage2_models"], list)
        self.assertGreaterEqual(len(h_json.get("stress14_categories", [])), 6)

        rnd = client.get("/api/random-test?category=all")
        self.assertEqual(rnd.status_code, 200)
        rnd_j = rnd.json()
        self.assertIn("input", rnd_j)
        self.assertIn("target", rnd_j)
        self.assertIn("category", rnd_j)

        r = client.post("/api/normalize", json={"text": "ko dc nha", "mode": "formal", "model": "stage1_stat"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("không", body["normalized"].lower())
        self.assertIn("được", body["normalized"].lower())

        empty = client.post("/api/normalize", json={"text": "   ", "mode": "casual"})
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json()["edits"], [])

        too_long = client.post("/api/normalize", json={"text": "a" * 2005, "mode": "casual"})
        self.assertEqual(too_long.status_code, 422)


if __name__ == "__main__":
    unittest.main()
