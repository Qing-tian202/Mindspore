import mindspore.ops as ops
from .training import train_step
#
# def train_step(data, label, model, loss_fn, optimizer):
#     """单步训练"""
#
#     def forward_fn(data, label):
#         logits = model(data)
#         loss = loss_fn(logits, label)
#         return loss, logits
#
#     grad_fn = mindspore.value_and_grad(
#         forward_fn,
#         grad_position=None,
#         weights=optimizer.parameters,
#         has_aux=True
#     )
#
#     (loss, _), grads = grad_fn(data, label)
#     optimizer(grads)
#
#     return loss


def train_covid(model, train_dataset, loss_fn, optimizer, epochs=10):
    """训练循环"""
    size = train_dataset.get_dataset_size()
    model.set_train()

    history = {'train_loss': [], 'val_acc': []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 50)

        # 训练
        epoch_loss = 0.0
        for batch, (data, label) in enumerate(train_dataset.create_tuple_iterator()):
            loss = train_step(data, label, model, loss_fn, optimizer)
            epoch_loss += loss.asnumpy()

            if batch % 10 == 0:
                loss_value = loss.asnumpy()
                current = batch
                print(f"loss: {loss_value:>7f}  [{current:>3d}/{size:>3d}]")

        avg_loss = epoch_loss / size
        history['train_loss'].append(avg_loss)
        print(f"平均损失: {avg_loss:.4f}")

    return history


def evaluate_covid(model, dataset):
    """评估模型"""
    model.set_train(False)
    correct = 0
    total = 0

    for data, label in dataset.create_tuple_iterator():
        output = model(data)
        pred = ops.argmax(output,dim=1)
        correct += (pred == label).sum().asnumpy()
        total += label.shape[0]

    accuracy = correct / total
    return accuracy