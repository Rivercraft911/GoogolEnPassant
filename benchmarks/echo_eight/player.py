"""Inference player with a frozen Echo and one small recurrent policy adjustment."""
import mlx.nn as nn
from gep.echo import EchoModel

if __package__:
    from .eight import Eight
else:
    from eight import Eight


class _Echo(EchoModel):
    def features(self, pieces, aux):
        # Pass the same board to the original scorer and the new readout.
        if aux is None:
            if pieces.ndim != 3 or pieces.shape[1:] != (64, 96):
                raise ValueError("Expected 64 frozen square features of width 96")
            return pieces
        return super().features(pieces, aux)


class Player(nn.Module):
    """One Echo pass followed by eight-way latent comparison. No search."""

    def __init__(self):
        super().__init__()
        self.echo = _Echo()
        self.echo.freeze()
        self.eight = Eight()
        self.eval()

    @classmethod
    def from_echo(cls, base_path, head_path=None):
        """Load a plain Echo and optionally a separately saved Eight."""
        net = cls()
        net.echo.load_weights(str(base_path), strict=True)
        if head_path is not None:
            net.eight.load_weights(str(head_path), strict=True)
        return net

    @classmethod
    def from_checkpoint(cls, combined_path):
        """Read one self-contained file saved by Player.save_weights."""
        net = cls()
        net.load_weights(str(combined_path), strict=True)
        return net

    def __call__(self, pieces, aux, moves, legal, refine=True, *, rounds=2, adjust=True):
        z = self.echo.features(pieces, aux)
        policy, value, reply = self.echo(z, None, moves, legal, refine=refine)
        if refine and adjust:
            policy = self.eight(z, moves, legal, policy, reply, rounds=rounds)
        return policy, value, reply
