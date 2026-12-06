#!/usr/bin/env python3
"""Restricted Boltzmann machine on the GPU, with a live view.

784 visible units (one per MNIST pixel) + n x n hidden units (20 x 20 at start,
`hidden` command), all stochastic 0/1.
"Restricted" = weights only between a visible and a hidden unit; none inside a
layer. Units in one layer are then independent given the other layer, so a whole
layer is sampled in one GPU step:

    p(h_j on) = sigmoid((v @ W + c)_j / T)      p(v_i on) = sigmoid((h @ W.T + a)_i / T)

Learning is the same two-phase rule as the classical machine,
    dW_ij = lr * (<v_i h_j> clamped  -  <v_i h_j> free)
with the free ("dream") statistics from networks that are never reset
(persistent contrastive divergence, Tieleman 2008).

Many copies of each network run at once (`copies` command); the window shows
copy 0 of each.
Commands arrive on the `ctl` FIFO (see ./bm).
"""
import gzip
import math
import os
import sys
import time

import numpy as np
import torch

SIDE, HSIDE = 28, 20  # HSIDE: hidden layer side at startup
NV = SIDE * SIDE
DATA = "/data"
HERE = os.path.dirname(os.path.abspath(__file__))
CTL = os.path.join(HERE, "ctl")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# what the `defaults` command restores; keep in step with RBM.__init__ and main()
DEFAULTS = ("temp 1", "lr 0.01", "digits all", "copies 256", "dream 1", "speed max")


def load(split):
    """MNIST images as 0/1 vectors on the device, plus labels (numpy)."""
    with gzip.open(f"{DATA}/{split}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, NV)
    with gzip.open(f"{DATA}/{split}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return torch.tensor(x > 127, dtype=torch.float32, device=DEV), y


def pick(data, digit, k=0):
    x, y = data
    return x[int(np.flatnonzero(y == digit)[k])]


def lin_ticks(lo, hi, n=4):
    """Round-number ticks (1/2/5 x 10^k steps) inside [lo, hi], at most ~n+1."""
    raw = (hi - lo) / n
    step = 10 ** math.floor(math.log10(raw))
    step *= next(m for m in (1, 2, 5, 10) if step * m >= raw)
    first = math.ceil(lo / step - 1e-9)
    return [k * step for k in range(first, math.floor(hi / step + 1e-9) + 1)]


def log_ticks(lo, hi):
    """1/2/5 x 10^k ticks inside [lo, hi]; only powers of ten if that is too many."""
    t = [(m, m * 10.0 ** k) for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
         for m in (1, 2, 5)]
    t = [(m, v) for m, v in t if lo <= v <= hi]
    return [v for m, v in t if len(t) <= 6 or m == 1]


class RBM:
    def __init__(self, train, seed=0):
        self.gen = torch.Generator(device=DEV).manual_seed(seed)
        self.train = train
        self.chains = 256  # parallel copies of each network
        self.hside, self.nh = HSIDE, HSIDE * HSIDE  # hidden layer: hside x hside units
        self.pool = torch.arange(len(train[0]), device=DEV)  # training examples in use
        self.T, self.lr, self.decay = 1.0, 0.01, 0.0002
        self.sleep = 1  # dream steps (hidden then visible) per learning cycle
        self.learning = False
        self.phase = "dream"
        self.hold = torch.zeros(NV, dtype=torch.bool, device=DEV)  # pinned visibles of Fv[0]
        self.Dv = self.batch()  # clamped networks: visibles = data
        self.Dh = self.coin(self.chains, self.nh)
        self.Fv = self.coin(self.chains, NV)  # free networks
        self.Fh = self.coin(self.chains, self.nh)
        self.reset()

    def rand(self, *shape):
        return torch.rand(*shape, device=DEV, generator=self.gen)

    def coin(self, *shape):
        return (self.rand(*shape) < 0.5).float()

    def batch(self):
        i = torch.randint(len(self.pool), (self.chains,), device=DEV, generator=self.gen)
        return self.train[0][self.pool[i]]

    def resize(self, n):
        """Change the number of copies; existing ones are kept or duplicated."""
        i = torch.arange(n, device=DEV) % self.chains
        self.Dv, self.Dh, self.Fv, self.Fh = self.Dv[i], self.Dh[i], self.Fv[i], self.Fh[i]
        self.chains = n

    def set_hidden(self, side):
        """Resize the hidden layer to side x side units. Units that still fit keep
        their weights and state (a unit's place in the square means nothing); extra
        ones start as reset() would make them; units past the new size are dropped."""
        old = {"W": self.W, "c": self.c, "signal": self.signal, "Dh": self.Dh, "Fh": self.Fh}
        keep = min(self.nh, side * side)
        self.hside, self.nh = side, side * side
        self.W = 0.01 * torch.randn(NV, self.nh, device=DEV, generator=self.gen)
        self.c = torch.zeros(self.nh, device=DEV)
        self.signal = torch.zeros(NV, self.nh, device=DEV)
        self.Dh, self.Fh = self.coin(self.chains, self.nh), self.coin(self.chains, self.nh)
        for name, was in old.items():
            getattr(self, name)[..., :keep] = was[..., :keep]

    def state(self):
        """Everything save/load keeps: the weights, and the dream so it can resume."""
        return {"W": self.W, "a": self.a, "c": self.c, "updates": self.updates, "Fv": self.Fv}

    def adopt(self, z):
        """Take over a saved state(), whatever hidden size it has."""
        self.set_hidden(math.isqrt(z["W"].shape[1]))
        self.W, self.a, self.c, self.updates = z["W"], z["a"], z["c"], z["updates"]
        self.signal.zero_()
        self.signal_n = 0
        if z.get("Fv") is not None and len(z["Fv"]) == self.chains:
            self.Fv = z["Fv"]  # else: copies changed since the save; dream restarts

    def reset(self):
        self.W = 0.01 * torch.randn(NV, self.nh, device=DEV, generator=self.gen)
        self.a = torch.zeros(NV, device=DEV)  # visible biases
        self.c = torch.zeros(self.nh, device=DEV)  # hidden biases
        self.updates = 0
        self.signal = torch.zeros(NV, self.nh, device=DEV)  # running average of dW
        self.signal_n = 0  # updates averaged so far
        self.fill = None  # persistent networks for completion()

    def p_hid(self, v):
        return torch.sigmoid((v @ self.W + self.c) / self.T)

    def p_vis(self, h):
        return torch.sigmoid((h @ self.W.T + self.a) / self.T)

    def sample(self, p):
        return (self.rand(p.shape) < p).float()

    def learn_step(self):
        Dv = self.Dv
        # skip a user-pinned copy (unless it is the only one)
        Fv = self.Fv[1:] if self.hold.any() and self.chains > 1 else self.Fv
        # hidden probabilities rather than samples: same expectation, less noise
        Dp, Fp = self.p_hid(Dv), self.p_hid(Fv)
        dW = Dv.T @ Dp / len(Dv) - Fv.T @ Fp / len(Fv)
        # Average dW over ~1000 updates before taking its size: one update's dW is
        # mostly sampling noise, which averages away; a real data/dream mismatch stays.
        self.signal.lerp_(dW, 0.001)
        self.signal_n += 1
        self.W += self.lr * (dW - self.decay * self.W)
        self.a += self.lr * (Dv.mean(0) - Fv.mean(0))
        self.c += self.lr * (Dp.mean(0) - Fp.mean(0))
        self.updates += 1

    def gap(self):
        """Mean |clamped - dream| co-activation frequency over all visible-hidden pairs."""
        if not self.signal_n:
            return float("nan")
        # divide out the zero start so early readings aren't biased low
        return float(self.signal.abs().mean()) / (1 - 0.999 ** self.signal_n)

    def completion(self, x, steps=20):
        """Hide the bottom half of digits x and let the net fill it in (at T=1, top
        half held); return the fraction of hidden pixels it gets right.

        The fill-in networks persist between calls, like the dream: a trained net
        needs ~100 steps to settle from scratch, far more than one call can afford.
        A pixel counts as "on" if the net turns it on in most of this call's steps.
        """
        lo = NV // 2
        if self.fill is None or self.fill.shape != x.shape:
            self.fill = x.clone()
            self.fill[:, lo:] = 0
        v, votes = self.fill, 0
        for _ in range(steps):
            h = self.sample(torch.sigmoid(v @ self.W + self.c))
            p = torch.sigmoid(h @ self.W.T + self.a)[:, lo:]
            v[:, lo:] = self.sample(p)
            votes = votes + p
        return float(((votes / steps > 0.5) == (x[:, lo:] > 0.5)).float().mean())

    def usage(self, x):
        """For each hidden unit, the bits of information its state carries about
        which of the digits x is showing (mutual information, at T=1):

            I_j = H(mean_v p_j(v)) - mean_v H(p_j(v)),   H(p) = entropy of a p-coin

        0 for a unit that is stuck on or off, 0 for one that flips at random
        whatever the digit, 1 for one firmly on for half the digits and off for the rest.
        """
        p = torch.sigmoid(x @ self.W + self.c)

        def H(q):
            return -(torch.xlogy(q, q) + torch.xlogy(1 - q, 1 - q)) / math.log(2)

        return (H(p.mean(0)) - H(p).mean(0)).clamp_min(0)

    def run(self):
        """Endless generator; each next() samples one whole layer (in every copy)."""
        while True:
            if self.learning:
                self.Dv = self.batch()
            self.phase = "wake"  # hidden units respond to clamped visibles
            self.Dh = self.sample(self.p_hid(self.Dv))
            yield
            self.phase = "dream"  # hidden, then visible, both free
            for _ in range(self.sleep):
                self.Fh = self.sample(self.p_hid(self.Fv))
                yield
                v = self.sample(self.p_vis(self.Fh))
                v[0, self.hold] = self.Fv[0, self.hold]
                self.Fv = v
                yield
            if self.learning:
                self.learn_step()


def selftest():
    train = load("train")
    bm = RBM(train)
    bm.pool = torch.tensor(np.flatnonzero(train[1] == 1), device=DEV)
    bm.learning = True
    run = bm.run()
    while bm.updates < 300:
        next(run)
    # after a little learning on "1"s the dreams should look like the data
    target = train[0][bm.pool].mean(0)
    corr = float(torch.corrcoef(torch.stack([bm.Fv.mean(0), target]))[0, 1])
    assert corr > 0.8, corr
    # metrics: completing unseen "1"s must beat guessing every hidden pixel is off
    ones = load("t10k")
    ones = ones[0][torch.tensor(np.flatnonzero(ones[1] == 1)[:500], device=DEV)]
    bm.completion(ones)
    score, blank = bm.completion(ones), 1 - float(ones[:, NV // 2:].mean())
    assert score > blank + 0.02, (score, blank)
    assert 0 < bm.gap() < 1, bm.gap()
    assert lin_ticks(87.1, 90.7) == [88, 89, 90] and lin_ticks(0, 77178, 5)[-1] == 60000
    assert log_ticks(0.19, 6.5) == [0.2, 0.5, 1, 2, 5] and log_ticks(0.001, 900) == [0.001, 0.01, 0.1, 1, 10, 100]
    # pinned units of the displayed dream must not move
    bm.hold[:NV // 2] = True
    before = bm.Fv[0, :NV // 2].clone()
    for _ in range(30):
        next(run)
    assert (bm.Fv[0, :NV // 2] == before).all()
    assert bm.Fv[1, :NV // 2].ne(before).any()  # other copies stay free
    # a cycle is 1 wake step + 2 layer steps per dream step
    bm.sleep = 3
    u = bm.updates
    while bm.updates == u:  # finish the cycle in progress
        next(run)
    steps, u = 0, bm.updates
    while bm.updates == u:
        next(run)
        steps += 1
    assert steps == 1 + 2 * 3, steps
    bm.sleep = 1
    # resizing keeps the displayed copy and learning keeps working
    for n in (1, 700):
        shown = bm.Fv[0].clone()
        bm.resize(n)
        assert bm.Fv.shape == (n, NV) and bm.Dh.shape == (n, bm.nh) and (bm.Fv[0] == shown).all()
        u = bm.updates
        while bm.updates < u + 3:
            next(run)
        assert bm.Dv.shape == (n, NV) and torch.isfinite(bm.W).all()
    # resizing the hidden layer: kept units keep their weights, learning carries on,
    # also when it lands in the middle of a cycle
    for side in (30, 7):
        kept, n = bm.W[:, :49].clone(), bm.updates
        next(run)
        bm.set_hidden(side)
        assert bm.W.shape == (NV, side * side) and (bm.W[:, :49] == kept).all()
        while bm.updates < n + 3:
            next(run)
        assert bm.Fh.shape == (bm.chains, side * side) and torch.isfinite(bm.W).all()
    saved = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bm.state().items()}
    bm.set_hidden(12)
    bm.adopt(saved)
    assert bm.hside == 7 and (bm.W == saved["W"]).all() and (bm.Fv == saved["Fv"]).all()
    for _ in range(5):
        next(run)
    bm.set_hidden(20)
    while bm.updates < n + 200:
        next(run)
    info = bm.usage(ones)
    assert info.shape == (bm.nh,) and 0 < float(info.mean()) < 1 and float(info.max()) <= 1
    x = torch.zeros(4, NV, device=DEV)
    x[::2, 0] = 1  # pixel 0 on in half the "digits"
    bm.W.zero_()
    bm.c.zero_()  # unit 1: coin flip whatever the input
    bm.c[0] = -50  # unit 0: stuck off
    bm.W[0, 2], bm.c[2] = 100, -50  # unit 2: on exactly when pixel 0 is on
    assert [round(float(v), 3) for v in bm.usage(x)[:3]] == [0, 0, 1]
    print(f"selftest ok on {DEV} (dream/data correlation {corr:.2f}, "
          f"completion {score:.1%} vs blank {blank:.1%}, signal {bm.gap():.1e})")


def main():
    import pygame

    train, test = load("train"), load("t10k")
    bm = RBM(train)
    run = bm.run()
    st = {"paused": False, "speed": None, "last": "started", "digits": "all"}
    weights = os.path.join(HERE, "weights.pt")
    device = torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (no GPU found!)"
    halves = {"top": np.s_[:SIDE // 2, :], "bottom": np.s_[SIDE // 2:, :],
              "left": np.s_[:, :SIDE // 2], "right": np.s_[:, SIDE // 2:], "all": np.s_[:, :]}

    def do(line):
        cmd, *a = line.split()
        k = int(a[1]) if a[1:] else 0
        if cmd == "learn":  # learn on|off
            bm.learning = {"on": True, "off": False}[a[0]]
        elif cmd == "temp":
            assert float(a[0]) > 0
            bm.T = float(a[0])
        elif cmd == "lr":
            bm.lr = float(a[0])
        elif cmd == "dream":  # dream <n>: dream steps per cycle (takes effect next cycle)
            assert 1 <= int(a[0]) <= 1000, "1 to 1000"
            bm.sleep = int(a[0])
        elif cmd == "hidden":  # hidden <n>: hidden layer becomes n x n units
            assert 1 <= int(a[0]) <= 100, "1 to 100"
            bm.set_hidden(int(a[0]))
        elif cmd == "copies":  # copies <n>: parallel copies of each network
            assert 1 <= int(a[0]) <= 65536, "1 to 65536"
            bm.resize(int(a[0]))
        elif cmd == "digits":  # digits 0 3 7 | digits all: what to train on
            keep = range(10) if a == ["all"] else [int(d) for d in a]
            bm.pool = torch.tensor(np.flatnonzero(np.isin(train[1], keep)), device=DEV)
            st["digits"] = " ".join(a)
        elif cmd == "show":  # show <digit> [k]: clamp a training digit (wake side)
            bm.Dv[0] = pick(train, int(a[0]), k)
        elif cmd == "cue":  # cue <digit> [k]: start the dream from a test digit
            bm.Fv[0] = pick(test, int(a[0]), k)
        elif cmd == "hold":  # hold top|bottom|left|right|all: pin dream visibles
            m = np.zeros((SIDE, SIDE), bool)
            m[halves[a[0]]] = True
            bm.hold = torch.tensor(m.ravel(), device=DEV)
        elif cmd == "free":
            bm.hold[:] = False
        elif cmd == "noise":  # noise [percent]: flip dream visibles that aren't held
            flip = (bm.rand(NV) < (float(a[0]) / 100 if a else 0.2)) & ~bm.hold
            bm.Fv[0, flip] = 1 - bm.Fv[0, flip]
        elif cmd == "random":
            free = ~bm.hold
            bm.Fv[0, free] = bm.coin(NV)[free]
        elif cmd == "pause":
            st["paused"] = True
        elif cmd == "run":
            st["paused"] = False
        elif cmd == "speed":  # speed <layer steps per second> | speed max
            st["speed"] = None if a[0] == "max" else float(a[0])
        elif cmd == "save":
            torch.save(bm.state(), weights)
        elif cmd == "load":
            bm.adopt(torch.load(weights, map_location=DEV))
            hist.clear()  # a different network: its history is not on record
        elif cmd == "defaults":  # settings back to startup values; weights untouched
            for c in DEFAULTS:
                do(c)
        elif cmd == "reset":  # forget everything learned, and the graphs with it
            bm.reset()
            hist.clear()
        elif cmd == "snap":  # save what the window shows to snapshot.png
            pygame.image.save(screen, os.path.join(HERE, "snapshot.png"))
        else:
            raise ValueError("unknown command")

    if not os.path.exists(CTL):
        os.mkfifo(CTL)
    # O_RDWR keeps the FIFO open with no writers, so reads never hit EOF
    ctl = os.open(CTL, os.O_RDWR | os.O_NONBLOCK)

    pygame.display.init()  # not pygame.init(): no audio device in the container
    pygame.font.init()
    pygame.display.set_caption("boltzmann-restricted")
    screen = pygame.display.set_mode((2400, 1300), pygame.RESIZABLE)
    font = pygame.font.Font(None, 30)
    small = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    owed, rate, done, mark = 0.0, 0.0, 0, time.time()
    # (weight updates, completion %, learning signal x1000, hidden-unit use in bits), for the graphs
    hist = []
    probe = test[0][:500]  # unseen digits for the completion score
    blank = 1 - float(probe[:, NV // 2:].mean())  # score of guessing "all off"
    score, scored = bm.completion(probe), time.time()
    info = bm.usage(probe)  # per hidden unit, bits about the digit

    def grid(units, side, x, y, size):
        """Draw side x side units as a square `size` pixels wide."""
        on = (units.reshape(side, side).T > 0).cpu().numpy().astype(np.uint8) * 255
        img = pygame.surfarray.make_surface(np.repeat(on[:, :, None], 3, axis=2))
        screen.blit(pygame.transform.scale(img, (size, size)), (x, y))

    def text(s, x, y, color=(170, 170, 170)):
        screen.blit(font.render(s, True, color), (x, y))

    INK, INK2, GRID = (239, 239, 239), (156, 156, 156), (56, 56, 56)

    def note(s, x, y, color=INK2, right=False):
        img = small.render(s, True, color)
        screen.blit(img, (x - img.get_width() if right else x, y))

    def chart(x, y, w, h, title, color, col, log=False, ref=None):
        """Line chart of hist column `col` against weight updates, axes fitted to
        the whole record. One measure per chart, never two y-scales on one."""
        pygame.draw.rect(screen, (25, 25, 25), (x, y, w, h))
        note(title, x + 12, y + 8, INK)
        pts = [(p[0], p[col]) for p in hist if math.isfinite(p[col]) and (p[col] > 0 or not log)]
        if not pts:
            note("no data yet: ./bm learn on", x + 12, y + 40)
            return
        px, py, pw, ph = x + 70, y + 40, w - 100, h - 78  # plot area
        f = math.log10 if log else float
        ys = [v for _, v in pts] + ([ref[0]] if ref else [])
        lo, hi = min(ys), max(ys)
        if log:
            lo, hi = lo / 1.15, hi * 1.15
        else:
            pad = (hi - lo) * 0.08 or 0.5
            lo, hi = lo - pad, hi + pad
        x0, x1 = pts[0][0], max(pts[-1][0], pts[0][0] + 1)
        to_x = lambda u: px + (u - x0) / (x1 - x0) * pw
        to_y = lambda v: py + ph - (f(v) - f(lo)) / (f(hi) - f(lo)) * ph
        for v in (log_ticks(lo, hi) if log else lin_ticks(lo, hi)):
            pygame.draw.line(screen, GRID, (px, to_y(v)), (px + pw, to_y(v)))
            note(f"{v:g}", px - 8, to_y(v) - 8, right=True)
        for u in lin_ticks(x0, x1, 5):
            if to_x(u) < px + pw - 190:  # keep clear of the axis name
                note(f"{int(u):,}", to_x(u) - 10, py + ph + 8)
        note("weight updates", px + pw, py + ph + 8, right=True)
        if ref:
            pygame.draw.line(screen, INK2, (px, to_y(ref[0])), (px + pw, to_y(ref[0])))
            note(ref[1], px + pw - 4, to_y(ref[0]) + 5, right=True)
        line = [(to_x(u), to_y(v)) for u, v in pts]
        if len(line) > 1:
            pygame.draw.lines(screen, color, False, line, 2)
        pygame.draw.circle(screen, color, line[-1], 5)

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
        try:
            lines = os.read(ctl, 65536).decode().splitlines()
        except BlockingIOError:
            lines = []
        for line in filter(str.strip, lines):
            try:
                do(line)
                st["last"] = line
            except Exception as err:
                st["last"] = f"BAD: {line} ({err!r})"
            print(st["last"], flush=True)

        if not st["paused"]:
            # as many layer steps as fit in ~12 ms, or the requested rate
            owed = owed + st["speed"] / 60 if st["speed"] else float("inf")
            stop = time.time() + 0.012
            while owed >= 1 and time.time() < stop:
                next(run)
                if DEV == "cuda":
                    torch.cuda.synchronize()  # GPU work is queued; wait so the budget is real
                owed -= 1
                done += 1
            owed = min(owed, 1e6) % 1 if st["speed"] else 0.0
        if time.time() - scored >= 0.5:  # ~6 ms of GPU twice a second
            score, scored = bm.completion(probe), time.time()
            info = bm.usage(probe)
            # nothing new unless weights moved; skip the untrained net, whose ~50%
            # score would squash everything after it into the top of the graph
            if bm.updates and (not hist or hist[-1][0] != bm.updates):
                hist.append((bm.updates, score * 100, bm.gap() * 1000, float(info.mean())))
            if len(hist) > 4000:
                # shortcut: halves resolution of the whole record when full (brief spikes
                # can vanish); keep full history on disk if that ever matters
                del hist[1::2]
        if time.time() - mark >= 1:
            rate, done, mark = done / (time.time() - mark), 0, time.time()

        w, h = screen.get_size()
        gap = 20
        # visible and hidden squares are the same size; 330: room for the graphs
        sq = SIDE * max(1, min((w - 5 * gap) // (4 * SIDE), (h - 150 - 330) // SIDE))
        net = 2 * sq + gap  # width of one network (visible + hidden)
        x0, y0 = (w - 2 * net - gap) // 2, 140
        screen.fill((60, 60, 60))
        live = (255, 200, 0)
        for v, hid, x, name in ((bm.Dv, bm.Dh, x0, "wake"), (bm.Fv, bm.Fh, x0 + net + gap, "dream")):
            active = not st["paused"] and bm.phase == name
            label = ("CLAMPED (wake): visible held on a digit" if name == "wake"
                     else "FREE (dream): every unit sampled")
            text(label, x, y0 - 30, live if active else (170, 170, 170))
            grid(v[0], SIDE, x, y0, sq)
            grid(hid[0], bm.hside, x + sq + gap, y0, sq)
            text(f"hidden {bm.hside} x {bm.hside}", x + sq + gap, y0 - 30)
        text(f"{'PAUSED' if st['paused'] else 'RUNNING'}   learning {'ON' if bm.learning else 'off'}   "
             f"T {bm.T:g}   lr {bm.lr:g}   weight updates {bm.updates:,}   digits {st['digits']}   "
             f"{rate:,.0f} layer steps/s   held {int(bm.hold.sum())}   | {st['last']}", 10, 8, live)
        text(f"restricted Boltzmann machine on {device}   {NV} visible + {bm.nh:,} hidden ({bm.hside} x {bm.hside})   {bm.chains:,} copies   "
             f"cycle = 1 wake step + {bm.sleep} dream step{'s' * (bm.sleep > 1)}",
             10, 38)
        top = y0 + sq + 20
        if h - top - 10 >= 150:
            cw = (2 * net + gap - 2 * gap) // 3  # three graphs across both networks
            ch = h - top - 10
            chart(x0, top, cw, ch,
                  f"Completion: {score:.1%} of hidden pixels right (bottom half of {len(probe)} unseen digits)",
                  (51, 140, 237), 1, ref=(blank * 100, f"all-off guess {blank:.1%}"))
            chart(x0 + cw + gap, top, cw, ch,
                  f"Learning signal: {f'{bm.gap() * 1000:.2f}' if bm.signal_n else 'none yet'} (data-vs-dream gap x1000, log scale)"
                  f"{'' if bm.learning else ' [frozen: learning off]'}",
                  (231, 102, 36), 2, log=True)
            chart(x0 + 2 * (cw + gap), top, cw, ch,
                  f"Hidden-unit use: {float(info.mean()):.2f} bits/unit average, "
                  f"{int((info < 0.05).sum())} of {bm.nh:,} idle (<0.05 bits)",
                  (0, 168, 136), 3)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    with torch.no_grad():
        selftest() if sys.argv[1:] == ["test"] else main()
