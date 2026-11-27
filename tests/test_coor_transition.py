import pytest

from pyflexlab.auxiliary import Flakes


def test_coor_transition_returns_expected_coordinates_and_prints_summary(capsys):
    result = Flakes.coor_transition(
        ref1=(-1, 0),
        ref1_new=(1, 1),
        ref2=(0, -1),
        ref2_new=(2, 2),
        target=(0, 0),
        suppress_print="plot",
    )

    assert result == pytest.approx((1.0, 2.0))
    output = capsys.readouterr().out
    assert "magnitude(length) ratio(new/old):100.0 %" in output
    assert "rot_angle:90.0" in output
    assert "disp:(2,1)" in output
    assert "coor in prac axes:1.0,2.0" in output


def test_coor_transition_suppress_print_true_outputs_nothing(capsys):
    result = Flakes.coor_transition(
        ref1=(-1, 0),
        ref1_new=(1, 1),
        ref2=(0, -1),
        ref2_new=(2, 2),
        target=(0, 0),
        suppress_print=True,
    )

    assert result == pytest.approx((1.0, 2.0))
    assert capsys.readouterr().out == ""
