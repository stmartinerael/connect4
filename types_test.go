package connect4

import "testing"

func TestPlayerHelpers(t *testing.T) {
	if PlayerOne.Opponent() != PlayerTwo {
		t.Fatalf("PlayerOne.Opponent() = %v, want %v", PlayerOne.Opponent(), PlayerTwo)
	}
	if PlayerTwo.Opponent() != PlayerOne {
		t.Fatalf("PlayerTwo.Opponent() = %v, want %v", PlayerTwo.Opponent(), PlayerOne)
	}
	if Player(99).Opponent() != NoPlayer {
		t.Fatalf("invalid player Opponent() = %v, want %v", Player(99).Opponent(), NoPlayer)
	}

	if PlayerOne.String() != "player_one" {
		t.Fatalf("PlayerOne.String() = %q", PlayerOne.String())
	}
	if PlayerTwo.String() != "player_two" {
		t.Fatalf("PlayerTwo.String() = %q", PlayerTwo.String())
	}
	if NoPlayer.String() != "none" {
		t.Fatalf("NoPlayer.String() = %q", NoPlayer.String())
	}
}

func TestStatusString(t *testing.T) {
	if StatusInProgress.String() != "in_progress" {
		t.Fatalf("StatusInProgress.String() = %q", StatusInProgress.String())
	}
	if StatusDraw.String() != "draw" {
		t.Fatalf("StatusDraw.String() = %q", StatusDraw.String())
	}
	if StatusWon.String() != "won" {
		t.Fatalf("StatusWon.String() = %q", StatusWon.String())
	}
	if Status(99).String() != "status(99)" {
		t.Fatalf("Status(99).String() = %q", Status(99).String())
	}
}
