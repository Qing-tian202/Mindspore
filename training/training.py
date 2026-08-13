import mindspore

# 3. Define function of one-step training
def train_step(data, label, model, loss_fn, optimizer):
    # 1. Define forward function
    def forward_fn(data, label):
        logits = model(data)
        loss = loss_fn(logits, label)
        return loss, logits

    # 2. Get gradient function
    grad_func = mindspore.value_and_grad(forward_fn, grad_position=None, weights=optimizer.parameters, has_aux=True)

    (loss, _), grads = grad_func(data, label)
    optimizer(grads)
    return loss

def train_minist(model, dataset,loss_fn,optimizer):
    size = dataset.get_dataset_size()
    model.set_train()
    for batch, (data, label) in enumerate(dataset.create_tuple_iterator()):
        loss = train_step(data, label,model,loss_fn,optimizer)

        if batch % 100 == 0:
            loss, current = loss.asnumpy(), batch
            print(f"loss: {loss:>7f}  [{current:>3d}/{size:>3d}]")
