# Playing Card VAE

A convolutional variational autoencoder, written in C# with TorchSharp, that squeezes a 100×100 photo of a playing card ace into **just 3 numbers** and then draws the card back from them. A small Windows app gives each of those 3 numbers its own slider, so you can move through the latent space and watch the generated card change.

![Real test cards on top, the VAE's reconstructions below](docs/reconstructions.png)

*Top row: real cards from the test set, which the model never saw in training. Bottom row: what the decoder draws from the 3 number code the encoder gives it.*

## How it works

**Encoder** (image to latent code)

| Layer | Output |
|---|---|
| Input RGB image | 3 × 100 × 100 |
| Conv2d 16, 4×4, stride 2 + LeakyReLU | 16 × 50 × 50 |
| Conv2d 32, 4×4, stride 2 + LeakyReLU | 32 × 25 × 25 |
| Conv2d 64, 5×5, stride 5 + LeakyReLU | 64 × 5 × 5 |
| Two linear heads | mean (3) and log variance (3) |

**Sampling** uses the reparameterisation trick: `z = mean + exp(0.5 · logvar) · ε`, with ε drawn from a standard normal, so the network can still be trained with backprop.

**Decoder** mirrors the encoder: a linear layer back to 64 × 5 × 5, then three `ConvTranspose2d` layers up to 3 × 100 × 100, with a sigmoid at the end so every pixel lands between 0 and 1.

**Loss** is the usual VAE pair: mean squared reconstruction error plus KL divergence, weighted `10,000,000 × MSE + 0.01 × KLD` so the model focuses on drawing the card well. Training uses Adam (learning rate 0.0001) for 2,000 full batch steps on CPU.

## Data

600 photos of aces, resized to 100 × 100:

| Suit | Images |
|---|---|
| Clubs | 120 |
| Diamonds | 129 |
| Hearts | 171 |
| Spades | 180 |

The last 10 images of each suit (40 in total) are held back as the test set.

## Results

With only 3 numbers to work with, the reconstructions are soft and blurry, but the model learns what matters most about each card: how bright the background is, whether the suit is red or black, and where the big centre pip sits. Unusual cards, like the dark ornate diamond, come back dark. The 40 test reconstructions are in [`CardVAE/VAE7TestOutputs`](CardVAE/VAE7TestOutputs).

## Run it

You need Windows (the explorer uses WinForms) and the .NET 8 SDK. Everything runs on the CPU.

```bash
cd CardVAE
dotnet run -- prepare   # read the card images and save them as tensors
dotnet run -- train     # train the VAE, save the model and write the test reconstructions
dotnet run              # open the latent space explorer
```

In the explorer, drag a slider and let go to redraw the card for that latent vector.

## Project layout

| File | What it does |
|---|---|
| `Program.cs` | Picks prepare, train or explore from the command line |
| `VAE.cs` | Ties the encoder and decoder together and does the sampling |
| `VAEEncoder.cs` / `VAEDecoder.cs` | The two halves of the network |
| `Trainer.cs` | Training loop, test loss and saving the reconstructions |
| `ImageDataLoaderSmallAces.cs` | Loads the images and splits train and test |
| `DisplayForm.cs` | The slider app |
| `MCToolkit.cs` | Image to tensor helpers |

## Built with

C#, .NET 8, [TorchSharp](https://github.com/dotnet/TorchSharp) and WinForms.
