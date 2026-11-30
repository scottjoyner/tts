from tts_agent.queue.priorities import PRIORITY_RANK, rank


def test_rank_known_priorities() -> None:
    assert rank('critical') == 0
    assert rank('interactive') == 1
    assert rank('background') == 2


def test_rank_unknown_priority_defaults_to_interactive() -> None:
    assert rank('not_a_priority') == 1
    assert rank('') == PRIORITY_RANK['interactive']
