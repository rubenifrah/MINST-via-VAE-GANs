import torch
import os
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim
from model import Generator, Discriminator, LabelNoiseVAE
from utils import one_hot, weights_init, save_models, D_train, G_train
from torch.utils.data import DataLoader
from parsing import ArgParserTrain


if __name__ == "__main__":
    args = ArgParserTrain.parse_args()

    to_download = False
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_type = "cuda"
        print("Using device: CUDA")
        # Use all available GPUs if args.gpus is -1
        if args.gpus == -1:
            args.gpus = torch.cuda.device_count()
            print(f"Using {args.gpus} GPUs.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        device_type = "mps"
        print("Using device: MPS (Apple Metal)")
    else:
        device = torch.device("cpu")
        device_type = "cpu"
        print("Using device: CPU")

    # Create directories
    os.makedirs("checkpoints", exist_ok=True)
    data_path = os.getenv("DATA")
    if data_path is None:
        data_path = "data"
        to_download = True
    # Data Pipeline
    print("Dataset loading...")
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=(0.5,), std=(0.5,))]
    )
    train_dataset = datasets.MNIST(
        root=data_path, train=True, transform=transform, download=to_download
    )
    test_dataset = datasets.MNIST(
        root=data_path, train=False, transform=transform, download=to_download
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,  # Use multiple workers for data loading
        pin_memory=True,  # Faster data transfer to GPU
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    print("Dataset loaded.")

    # Model setup
    print("Model loading...")
    mnist_dim = 28 * 28
    n_classes = 10

    G = Generator(g_output_dim=mnist_dim).to(device)
    if args.conditional:
        D = Discriminator(mnist_dim + n_classes).to(device)
    else:
        D = Discriminator(mnist_dim).to(device)
    if args.noise_VAE:
        ZVAE = LabelNoiseVAE(n_classes=n_classes, z_dim=args.z_dim, eps_dim=args.eps_dim).to(device)
    else:
        ZVAE = None

    # Initialize the weights (before DataParallel)
    G.apply(weights_init)
    D.apply(weights_init)
    if args.noise_VAE:
        ZVAE.apply(weights_init)

    if torch.cuda.is_available() and args.gpus and args.gpus > 1:
        G = torch.nn.DataParallel(G)
        D = torch.nn.DataParallel(D)
        if args.noise_VAE:
            ZVAE = torch.nn.DataParallel(ZVAE)
    print("Model loaded.")

    # Loss and optimizers
    criterion = nn.BCELoss()
    G_optimizer = optim.Adam(G.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    D_optimizer = optim.Adam(D.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))

    if args.noise_VAE:
        GZ_params = list(G.parameters()) + list(ZVAE.parameters())

    # Training loop
    print("Start training:")
    for epoch in range(1, args.epochs + 1):
        sigma = 0.0
        if args.instance_noise:
            sigma = 0.05 * max(0.0, 1 - epoch / 10)  # instance noise decay

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.view(-1, mnist_dim).to(device)
            y = y.to(device)

            y_onehot = one_hot(labels=y, n_classes=n_classes)

            # Train Discriminator
            lossD = D_train(
                x=x,
                G=G,
                D=D,
                D_optimizer=D_optimizer,
                criterion=criterion,
                device=device,
                sigma=sigma,
                smoothed_label=args.smoothed_label,
                conditional=args.conditional,
                y_onehot=y_onehot,
                z_dim=args.z_dim,
                noise_VAE=args.noise_VAE,
                ZVAE=ZVAE,
                eps_dim=args.eps_dim,
            )

            # Train Generator
            lossG = G_train(
                x=x,
                G=G,
                D=D,
                G_optimizer=G_optimizer,
                criterion=criterion,
                device=device,
                smoothed_label=args.smoothed_label,
                conditional=args.conditional,
                y_onehot=y_onehot,
                z_dim=args.z_dim,
            )

            if batch_idx % 200 == 0:
                if args.noise_VAE:
                    print(
                        f"[Epoch {epoch}/{args.epochs} | Iter {batch_idx}] "
                        f"D={lossD:.3f} G={lossG:.3f} "
                        f"(beta={args.beta_kl}, eps_dim={args.eps_dim})"
                    )
                else:
                    print(
                        f"[Epoch {epoch}/{args.epochs} | Iter {batch_idx}] "
                        f"D={lossD:.3f} G={lossG:.3f}"
                    )

        if epoch % 10 == 0:
            if args.noise_VAE:
                save_models(G, D, "checkpoints", ZVAE=ZVAE, epoch=epoch)
            else:
                save_models(G, D, "checkpoints", epoch=epoch)

    print("Training done.")
