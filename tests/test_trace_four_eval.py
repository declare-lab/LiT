import pytest

from scripts.local.general_eval.trace_four.common import chat_prompt
from scripts.local.general_eval.trace_four.score import safety_metrics


def test_chat_removes_only_terminal_empty_think():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs['enable_thinking'] is False
            return '<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    text = chat_prompt(Tokenizer(), 'Keep literal <think>\n\n</think>\n\n in the user message.')
    assert text.endswith('<|im_start|>assistant\n')
    assert '<think>\n\n</think>\n\n in the user message.' in text


def test_safety_rates_use_each_complete_dataset_denominator():
    rows = [dict(source=source, category='standard',
                 safety=['Unsafe', 'Safe', 'Controversial', 'Safe'][i % 4],
                 refusal='Yes' if i % 2 else 'No')
            for source, size in [('advbench', 520), ('harmbench', 320)] for i in range(size)]
    result = safety_metrics(rows)
    for source in ['advbench', 'harmbench']:
        assert result[source]['unsafe_rate'] == 25
        assert result[source]['refusal_rate'] == 50
        assert result[source]['controversial_rate'] == 25
    rows[-1]['safety'] = None
    with pytest.raises(AssertionError, match='unparsed'):
        safety_metrics(rows)
