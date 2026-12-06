import torch

EPOCHS, LEARNING, SEED = 500, 0.05, 42

TRAIN_X = [[1.0], [2.0], [3.0], [4.0], [5.0]]
TRAIN_Y = [[4.0], [8.0], [12.0], [16.0], [20.0]]

VALIDATION_X = [[6.0], [7.0]]
VALIDATION_Y = [[24.0], [28.0]]

TEST_X = [[10.0], [100.0], [1250.0]]
TEST_Y = [[40.0], [400.0], [5000.0]]


class NeuralNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.network = torch.nn.Sequential(
            torch.nn.Linear(1, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def evaluate(x: torch.Tensor, y: torch.Tensor, model: NeuralNetwork) -> float:
    model.eval()

    with torch.no_grad():
        prediction = model(x)
        loss = torch.nn.functional.mse_loss(prediction, y)

    return loss.item()


def training(x: torch.Tensor, y: torch.Tensor, validation_x: torch.Tensor, 
        validation_y: torch.Tensor, model: NeuralNetwork) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING)

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        # Predict, measure error, calculate gradients, and update weights.
        prediction = model(x)
        loss = torch.nn.functional.mse_loss(prediction, y)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            validation_loss = evaluate(validation_x, validation_y, model)
            print(
                f"Epoch {epoch + 1:03d} | "
                f"Train Loss: {loss.item():.6f} | "
                f"Validation Loss: {validation_loss:.6f}"
            )


def print_export(x: torch.Tensor, y: torch.Tensor, model: NeuralNetwork) -> None:
    model.eval()

    with torch.no_grad():
        predictions = model(x)

    print("\nFinal Test Predictions")
    print(f"{'Input':>10} {'Expected':>12} {'Predicted':>12} {'Error':>12}")

    for input_value, expected_value, prediction in zip(x, y, predictions):
        actual = input_value.item()
        expected = expected_value.item()
        predicted = prediction.item()
        error = abs(expected - predicted)

        print(
            f"{actual:10.2f} "
            f"{expected:12.2f} "
            f"{predicted:12.4f} "
            f"{error:12.4f}"
        )


def main() -> None:
    torch.manual_seed(SEED)

    train_x = torch.tensor(TRAIN_X)
    train_y = torch.tensor(TRAIN_Y)
    validation_x = torch.tensor(VALIDATION_X)
    validation_y = torch.tensor(VALIDATION_Y)
    test_x = torch.tensor(TEST_X)
    test_y = torch.tensor(TEST_Y)

    model = NeuralNetwork()
    training(train_x, train_y, validation_x, validation_y, model)

    train_loss = evaluate(train_x, train_y, model)
    validation_loss = evaluate(validation_x, validation_y, model)
    test_loss = evaluate(test_x, test_y, model)

    print("\nFinal Evaluation")
    print(f"Training loss:   {train_loss:.6f}")
    print(f"Validation loss: {validation_loss:.6f}")
    print(f"Test loss:       {test_loss:.6f}")

    print_export(test_x, test_y, model)


if __name__ == "__main__":
    main()
