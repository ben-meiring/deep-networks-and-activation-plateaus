from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
parts = [root / p for p in ['checkpoints.npz.part01', 'checkpoints.npz.part02', 'checkpoints.npz.part03']]
expected = '0cc7ee8448afec45f3d13f54ed1612a2d96d468bf31f0ef611b3eec55689d275'
out = root / "checkpoints.npz"
if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == expected:
    print("Checkpoint already restored and verified.")
else:
    data = b"".join(p.read_bytes() for p in parts)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Checkpoint SHA-256 mismatch; check all three parts.")
    out.write_bytes(data)
    print("Restored and verified", out)
