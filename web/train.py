import json

from scalargrad import SGD, Value


def train(learning_rate, steps):
    if not 0.02 <= learning_rate <= 1.18 or steps not in (10, 20, 40):
        raise ValueError("Invalid training settings.")

    parameter = Value(-2.0)
    optimizer = SGD([parameter], lr=learning_rate)
    losses = [(parameter - 3.0).data ** 2]

    for _ in range(int(steps)):
        optimizer.zero_grad()
        loss = (parameter - 3.0) ** 2
        loss.backward()
        optimizer.step()
        losses.append((parameter.data - 3.0) ** 2)

    return {"losses": losses, "weight": parameter.data}
