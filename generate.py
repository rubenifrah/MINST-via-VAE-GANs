import torch
import torchvision
import os

from model import Generator, LabelNoiseVAE
from utils import load_model, one_hot, find_latest_noise_vae_ckpt
from parsing import ArgParserGenerate


if __name__ == "__main__":
    args = ArgParserGenerate.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using device: CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    print("Model Loading...")
    # Model Pipeline
    mnist_dim = 784

    # Generator
    G = Generator(g_output_dim=mnist_dim).to(device)
    G = load_model(G, args.generator_ckpt_dir, device)
    if torch.cuda.device_count() > 1:
        G = torch.nn.DataParallel(G)
    G.eval()

    # LabelNoiseVAE
    ZVAE = LabelNoiseVAE(n_classes=args.n_classes, z_dim=args.z_dim, eps_dim=args.eps_dim).to(
        device
    )
    zv_path = args.noise_vae_ckpt_path or find_latest_noise_vae_ckpt(args.generator_ckpt_dir)
    if zv_path and os.path.isfile(zv_path):
        state = torch.load(zv_path, map_location=device)
        try:
            ZVAE.load_state_dict(state)
        except RuntimeError:
            ZVAE.module.load_state_dict(state)
        print(f"Loaded Noise VAE from {zv_path}")
    else:
        print("Warning: No noise VAE checkpoint found, using random init.")

    if torch.cuda.device_count() > 1:
        ZVAE = torch.nn.DataParallel(ZVAE)
    ZVAE.eval()

    print("Models loaded.\n")

    print("Start Generating")
    os.makedirs("samples", exist_ok=True)

    n_generated = 0
    current_label = 0

    with torch.no_grad():
        while n_generated < args.n_samples:

            B = min(args.batch_size, args.n_samples - n_generated)
            y = torch.arange(current_label, current_label + B, device=device) % args.n_classes
            current_label = int((current_label + B) % args.n_classes)

            y_onehot = one_hot(y, args.n_classes)

            eps = torch.randn(B, args.eps_dim, device=device) * args.eps_std

            z, mu, logvar = ZVAE(y_onehot, eps)
            z = mu if args.use_mu else z
            z_conditional = torch.cat([z, y_onehot], dim=1)

            x_fake = G(z_conditional).reshape(B, 1, 28, 28)
            # x_fake = (x_fake + 1) / 2  # denormalize to [0,1]

            for k in range(B):
                label_k = int(y[k].item())
                save_path = os.path.join(
                    "samples", f"{n_generated}.png"
                )  # ("samples", f"{n_generated}_{label_k}.png")
                torchvision.utils.save_image((x_fake[k : k + 1] + 1.0) / 2.0, save_path)
                n_generated += 1
                if n_generated >= args.n_samples:
                    break

    print(f"Generated {n_generated} samples saved in ./samples")
