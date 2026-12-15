using System;
using TorchSharp;
using static TorchSharp.torch;

namespace CardVAE
{
    public class Program
    {
        // dotnet run -- prepare   read the card images and save them as tensors
        // dotnet run -- train     train the VAE and write the test reconstructions
        // dotnet run              open the latent space explorer
        [STAThread]
        static void Main(string[] args)
        {
            string mode = args.Length > 0 ? args[0].ToLowerInvariant() : "explore";

            if (mode == "prepare")
            {
                var loader = new ImageDataLoaderSmallAces();
                loader.LoadAndSave();
                Console.WriteLine($"Saved {loader.TrainSetSize} training and {loader.TestSetSize} test images.");
            }
            else if (mode == "train")
            {
                new Trainer();
            }
            else
            {
                Application.Run(new DisplayForm());
            }
        }
    }
}
