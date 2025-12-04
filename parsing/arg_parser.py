"""Argument parser for training Conditional GAN on MNIST dataset."""

import argparse


class ArgParserTrain:
    """Argument parser for training GAN on MNIST dataset."""

    @staticmethod
    def get_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Train GAN on MNIST dataset.")
        parser.add_argument(
            "--epochs", type=int, default=100, help="Number of epochs for training."
        )
        parser.add_argument(
            "--batch_size", type=int, default=128, help="Size of mini-batches for SGD."
        )
        parser.add_argument(
            "--lr_g", type=float, default=0.0002, help="Learning rate for Generator."
        )
        parser.add_argument(
            "--lr_d", type=float, default=0.0001, help="Learning rate for Discriminator."
        )
        parser.add_argument(
            "--beta1", type=float, default=0.5, help="Beta1 hyperparameter for Adam optimizer."
        )
        parser.add_argument(
            "--beta2", type=float, default=0.999, help="Beta2 hyperparameter for Adam optimizer."
        )
        parser.add_argument(
            "--gpus", type=int, default=-1, help="Number of GPUs to use (-1 for all available)."
        )
        parser.add_argument(
            "--instance_noise", action="store_true", help="Use instance noise during training."
        )
        parser.add_argument(
            "--smoothed_label", type=float, default=1.0, help="Smoothed label value."
        )
        parser.add_argument(
            "--metrics_path",
            type=str,
            default="metrics_log/metrics_history.csv",
            help="Path to the metrics CSV file.",
        )
        parser.add_argument(
            "--z_dim",
            type=int,
            default=90,
            help="Latent z dim expected by G (z_dim + n_classes = 100).",
        )
        parser.add_argument(
            "--conditional", action="store_true", help="Use conditional GAN training."
        )
        parser.add_argument(
            "--noise_VAE", action="store_true", help="Use noise VAE for label noise."
        )
        parser.add_argument(
            "--beta_kl", type=float, default=0.01, help="Weight of KL for the noise VAE."
        )
        parser.add_argument(
            "--eps_dim",
            type=int,
            default=16,
            help="Dimensionality of input noise eps for the noise VAE.",
        )

        return parser

    @staticmethod
    def parse_args():
        """Returns argparse.Namespace"""
        return ArgParserTrain.get_parser().parse_args()


class ArgParserGenerate:
    """Argument parser for generating samples using Generator + LabelNoiseVAE."""

    @staticmethod
    def get_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Generate samples using Generator + LabelNoiseVAE."
        )
        parser.add_argument(
            "--batch_size", type=int, default=512, help="Batch size for generation."
        )
        parser.add_argument(
            "--n_classes", type=int, default=10, help="Number of classes (10 for MNIST)."
        )
        parser.add_argument(
            "--z_dim",
            type=int,
            default=90,
            help="Latent z dim expected by G (z_dim + n_classes = 100).",
        )
        parser.add_argument(
            "--eps_dim",
            type=int,
            default=16,
            help="Dimensionality of input noise eps for LabelNoiseVAE.",
        )
        parser.add_argument(
            "--n_samples", type=int, default=10000, help="Total number of samples to generate."
        )
        parser.add_argument(
            "--use_mu",
            action="store_true",
            help="Use mean (mu) instead of sampling z (deterministic).",
        )
        parser.add_argument(
            "--eps_std",
            type=float,
            default=1.0,
            help="Stddev to scale input eps ~ N(0, eps_std^2).",
        )
        parser.add_argument(
            "--generator_ckpt_dir",
            type=str,
            default="checkpoints",
            help="Dir of Generator checkpoints.",
        )
        parser.add_argument(
            "--noise_vae_ckpt_path",
            type=str,
            default="",
            help="Path to LabelNoiseVAE checkpoint (.pt).",
        )

        return parser

    @staticmethod
    def parse_args():
        """Returns argparse.Namespace"""
        return ArgParserGenerate.get_parser().parse_args()
