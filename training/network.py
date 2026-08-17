import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'sim'))
import torch
import torch.nn as nn
from crsim.env import N_SCALAR


class Network(nn.Module):
    """Board (11ch 16x9) + 94 scalars in -> 577 action scores + 1 board value out.

    Shape journey (B = how many matches at once; 144 = 16x9 board cells):

        spatial (B, 11, 16, 9)   11 measurements per cell   <- our language
        scalars (B, 94)          board-wide numbers         <- our language
          |  input_conv + scalar_injector
        (B, 64, 16, 9)           64 opinions per cell       <- its language
          |  trunk (reasoning: sight grows 3x3 -> 9x9 cells)
        (B, 64, 16, 9)           same board, deeper opinions
          |  split:
          |-- action_head        (B, 4, 16, 9) -> flatten -> 576 scores
          |-- pool to (B, 64), then:
          |     noop_head        1 score   -> together: logits (B, 577)
          |     value_head       value (B,)                 <- our language
    """

    def __init__(self):
        super().__init__()

        # raw board -> 64 learned features per cell (3x3 look, padding keeps 16x9)
        self.input_conv = nn.Conv2d(11, 64, 3, padding=1)

        # the 94 loose numbers (elixir, hand, ...) -> 64, added to every cell in forward
        self.scalar_injector = nn.Linear(N_SCALAR, 64)

        # thinking: each 3x3 conv lets a cell see 1 cell further;
        # ReLUs between convs are what makes stacking them useful
        self.trunk = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )

        # per cell: 4 scores = "play hand slot 0..3 HERE" (4 x 144 = 576 actions)
        self.action_head = nn.Conv2d(64, 4, 1)

        # the 577th action: "do nothing", scored from a whole-board average
        self.noop_head = nn.Linear(64, 1)

        # the critic: whole-board average -> "am I winning?" (can be negative)
        self.value_head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, spatial, scalars):
        board = self.input_conv(spatial)               # (B, 64, 16, 9)
        news = self.scalar_injector(scalars)           # (B, 64)

        h = torch.relu(board
                       + news[:, :, None, None])       # news reaches every cell
        h = self.trunk(h)                              # (B, 64, 16, 9)

        pooled = h.mean(dim=(2, 3))                    # (B, 64) board summary

        cell_scores = self.action_head(h).flatten(1)   # (B, 576)
        noop_score = self.noop_head(pooled)            # (B, 1)

        # no-op MUST be index 0 — the env decodes action 0 as "wait"
        logits = torch.cat((noop_score, cell_scores), dim=1)   # (B, 577)

        value = self.value_head(pooled).squeeze(-1)    # (B,)
        return logits, value
