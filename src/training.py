import torch

# copied from project 2, hopefully it works


def load_checkpoint(ckpt_file, model_class):
    '''
    Load the model from a saved checkpoint.

    Returns model, ck
    '''
    ck= torch.load(ckpt_file)
    if ck['model_class'] != model_class.__name__:
        raise ValueError(f"{ckpt_file.name} holds a {ck['model_class']}, not a {model_class.__name__}")
    model= model_class(**ck['model_params'])
    model.load_state_dict(ck['model'])
    return model, ck

def train(*, model, opt, sched, X_train, Y_train, X_test, Y_test, loss_fn, ckpt_file, model_params, hyperparams, info):

    history= dict(train_loss=[], test_loss=[], lr=[])
    start_epoch= 0

    # load a saved checkpoint file if it exists, fail if parameters are different
    if ckpt_file.exists():
        ck= torch.load(ckpt_file)
        saved_hp= {k: v for k, v in ck['hyperparams'].items() if k != 'n_epochs'}
        current_hp= {k: v for k, v in hyperparams.items() if k != 'n_epochs'}
        if ck['model_params'] != model_params or saved_hp != current_hp:
            raise ValueError(f'{ckpt_file.name} was trained with different settings; '
                             'change the run name or delete the checkpoint')

        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        torch.set_rng_state(ck['torch_rng'])
        history= ck['history']
        start_epoch= ck['epoch'] + 1
        print(f'resuming {ckpt_file.name} at epoch {start_epoch}')

    def save_checkpoint(epoch):
        model_class= type(model).__name__
        ck= dict(
            model=model.state_dict(),
            model_class=model_class,
            opt=opt.state_dict(),
            sched=sched.state_dict(),
            torch_rng=torch.get_rng_state(),
            epoch=epoch,
            history=history,
            hyperparams=hyperparams,
            model_params=model_params,
            **info
        )
        # save a temp file first to avoid checkpoint destruction
        tmp= ckpt_file.with_suffix('.tmp')
        torch.save(ck, tmp)
        tmp.replace(ckpt_file)

    batch_size= hyperparams['batch_size']

    for epoch in range(start_epoch, hyperparams['n_epochs']):

        perm= torch.randperm(len(X_train))

        loss_sum= 0.0

        # train batches
        for i in range(0, len(X_train), batch_size):
            idx= perm[i:i+batch_size]
            Y_model= model(X_train[idx])
            loss= loss_fn(Y_model,Y_train[idx])

            opt.zero_grad()
            loss.backward()
            opt.step()

            # loss.item since the loss is a torch scalar,
            # len(idx) acconts for the possibility of a batch at the end with less
            # than batch_size elements
            loss_sum += loss.item() * len(idx)

        # save lr
        history['lr'].append(sched.get_last_lr()[0])
        sched.step()

        history['train_loss'].append(loss_sum / len(X_train))
        with torch.no_grad():
            history['test_loss'].append(loss_fn(model(X_test), Y_test).item())

        save_checkpoint(epoch)

        print(f"epoch {epoch:4d}  train {history['train_loss'][-1]:.6e}  test {history['test_loss'][-1]:.6e}")

    return history