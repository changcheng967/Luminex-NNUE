"""Which lanes of the first layer a network can best do without, and what the other lanes' weights in the second layer become. One lane after the other goes, each time the one whose part the others
make up for best: optimal brain surgeon (Hassibi and Stork 1993) for whole lanes, which every readout reads twice, for the side to move and for the other one."""
import torch


def close_lanes(C, M, W, many, keep):
    """C [b, 2n + 1, 2n + 1]: for each readout the mean products of its inputs, n lanes of the side to move, n of the other side and a one. M [b, m, m]: how much the loss hangs on its first m sums.
    W [b, k, 2n + 1]: its weights, the bias last. Closes so many lanes and none of `keep`. Gives the weights, nought at the closed lanes and elsewhere those that come nearest to the sums as they were,
    the closed lanes in their order and the loss that each one costs"""
    n, m = (C.shape[1] - 1) // 2, M.shape[1]
    P, W, lane = torch.linalg.inv(C), W.clone(), torch.arange(n, device=C.device)
    open_ = torch.ones(n, dtype=torch.bool, device=C.device)
    open_[keep] = False
    closed, costs = [], []
    for _ in range(many):
        p, q, c = P[:, lane, lane], P[:, lane + n, lane + n], P[:, lane, lane + n]
        own, other = W[:, :m, :n], W[:, :m, n:2 * n]
        part = lambda x, y: torch.einsum("bjl,bjk,bkl->bl", x, M, y)   # noqa: E731
        cost = ((q * part(own, own) - 2 * c * part(own, other) + p * part(other, other)) / (p * q - c * c)).sum(0).masked_fill(~open_, torch.inf)
        k = int(cost.argmin())
        s = [k, k + n]
        G = torch.linalg.solve(P[:, s][:, :, s], P[:, s])
        W, P = W - W[:, :, s] @ G, P - P[:, :, s] @ G
        W[:, :, s], P[:, s], P[:, :, s] = 0, 0, 0
        open_[k] = False
        closed.append(k)
        costs.append(float(cost[k]))
    return W, closed, costs


if __name__ == "__main__":   # against least squares over the lanes that stay, on made up numbers
    gen, n, b = torch.Generator().manual_seed(1), 7, 3
    X = torch.rand((b, 4000, 2 * n + 1), generator=gen, dtype=torch.float64)
    X[:, :, 3] = 0.6 * X[:, :, 5] + 0.4 * X[:, :, 3]
    X[:, :, -1] = 1
    W, R = torch.randn((b, 5, 2 * n + 1), generator=gen, dtype=torch.float64), torch.randn((b, 4, 4), generator=gen, dtype=torch.float64)
    C, M = X.transpose(1, 2) @ X / X.shape[1], R @ R.transpose(1, 2)
    new, closed, costs = close_lanes(C, M, W, 3, [0, 1])

    def best(lanes):   # the weights without these lanes and what that costs
        stay = [i for i in range(2 * n + 1) if i % n not in lanes or i == 2 * n]
        w = torch.zeros_like(W)
        w[:, :, stay] = torch.linalg.solve(C[:, stay][:, :, stay], (W @ C)[:, :, stay].transpose(1, 2)).transpose(1, 2)
        d = (W - w)[:, :4]
        return w, float((M * (d @ C @ d.transpose(1, 2))).sum())
    w, cost = best(closed)
    ok = float((w - new).abs().max()) < 1e-9 and abs(sum(costs) / cost - 1) < 1e-9 and not set(closed) & {0, 1}
    for i, k in enumerate(closed):   # each one is the cheapest at its turn
        ok = ok and best(closed[:i + 1])[1] <= min(best(closed[:i] + [x])[1] for x in range(2, n) if x not in closed[:i]) * (1 + 1e-9)
    print("ok" if ok else "FAIL", closed, [round(x, 4) for x in costs], round(cost, 4))
