import unittest
from scripts.x369_formal_completion import canonical
from scripts.x369_corpus_admission import digest
from scripts.x369_formal_completion_score import score
class CompletionScore(unittest.TestCase):
    def test_exact_is_not_kernel(self):
        t=dict(id="x",family="lean",split="development",mode="proof-body",prefix="theorem ",suffix="\n")
        p=dict(schema="x369.formal-completion-prompts.v1",tasks=[t])
        ph=digest(canonical(p));th=digest(canonical(t))
        r=dict(schema="x369.formal-completion-private.v1",prompts_sha256=ph,
            references=[dict(id="x",task_sha256=th,target="test",source_sha256=digest(b"theorem test\n"),
                             original_target_in_visible_context=False)])
        c=dict(schema="x369.formal-causal-completion.v1",prompts_sha256=ph,checkpoint_sha256="x",
            split="development",candidate=dict(id="x",task_sha256=th,answer="test",
            dropped_prefix_tokens=0,generated_unknown_tokens=0))
        raw,s=score(p,r,c)
        self.assertEqual(raw,b"theorem test\n")
        self.assertTrue(s["exact_match"])
        self.assertFalse(s["kernel_acceptance"])
        self.assertFalse(s["candidate_executed"])
        c["candidate"]["task_sha256"]="bad"
        with self.assertRaisesRegex(ValueError,"identity"):score(p,r,c)
