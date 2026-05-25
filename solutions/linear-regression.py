import torch

import torch.nn as nn

class LinearRegression:
    def closed_form(self, X, y):
        ones = torch.ones(X.size(0), 1)
        X_aug = torch.cat([X, ones], dim=1)
        theta = torch.linalg.lstsq(X_aug, y).solution
        return theta[:-1], theta[-1]

    def gradient_descent(self, X, y, lr=0.01, steps=1000):
        N, D = X.shape
        w = torch.zeros(D)
        b = torch.zeros(())
        for _ in range(steps):
            err = X @ w + b - y
            w = w - lr * 2.0 * X.T @ err / N
            b = b - lr * 2.0 * err.mean()
        return w, b

    def nn_linear(self, X, y, lr=0.01, steps=1000):
        # 用 nn.Linear + Adam 拟合
        N, D = X.shape
        model = nn.Linear(D, 1)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        y_col = y.view(-1, 1)
        for _ in range(steps):
            opt.zero_grad()
            loss_fn(model(X), y_col).backward()
            opt.step()
        return model.weight.detach().view(-1), model.bias.detach().view(()).clone()
