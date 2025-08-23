
# GPTScheduler
def build_scheduler(optimizer, warmup_steps, total_steps, base_lr, min_lr=1e-5):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return (min_lr / base_lr) + (1 - (min_lr / base_lr)) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scheduler = build_scheduler(optimizer, warmup_steps=MASTER_CONFIG['warmup_steps'],
                                total_steps=MASTER_CONFIG['epochs'], base_lr=MASTER_CONFIG['lr'])
# ///