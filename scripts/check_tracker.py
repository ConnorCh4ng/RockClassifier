from torch.utils.tensorboard import SummaryWriter
import math

writer = SummaryWriter(log_dir="runs/dummy")
for step in range(100):
    writer.add_scalar("dummy/sine", math.sin(step / 10), step)
writer.close()