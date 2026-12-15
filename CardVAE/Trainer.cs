using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using static TorchSharp.torch;
using TorchSharp;

namespace CardVAE
{
    public class Trainer
    {
        public Trainer()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string projectDir = System.IO.Path.GetFullPath(System.IO.Path.Combine(baseDir, "..", "..", ".."));

            Console.WriteLine("Loading Images....");
            ImageDataLoaderSmallAces data = new ImageDataLoaderSmallAces();
            data.LoadFromSaved();
            Console.WriteLine("Image Loading Complete");
            long[] zshape = data.z.shape;
            long[] ztestshape = data.ztest.shape;
            Console.WriteLine(data.z.ToString());

            int NrLatent = 3;
            float eta = 0.0001f;
            var myvae = new VAE(NrLatent);
            var loss = nn.MSELoss();
            var optimizer = torch.optim.Adam(myvae.parameters(), eta);

            for (int g = 0; g <= 2000; g++)
            {
                var (outputs, meanvals, logvarvals) = myvae.forward(data.z);
                var mseerror = loss.forward(outputs, data.z);
                var KLDloss = -0.5 * torch.sum(1 + logvarvals - meanvals.pow(2) - logvarvals.exp());
                var error = 10000000 * mseerror + 0.01 * KLDloss;

                if (g % 50 == 0) myvae.saveVAE("VAETest");
                Console.WriteLine(g + " Total " + error.item<float>() + " MSE " + mseerror.item<float>() + " KLD " + KLDloss.item<float>());

                myvae.zero_grad();
                error.backward();
                optimizer.step();

                System.GC.Collect();
            }
            Console.WriteLine("Training Complete");

            myvae.loadVAE("VAETest");
            var (outputsz, meanvalsz, logvarvalsz) = myvae.forward(data.ztest);
            var zout = outputsz.reshape(ztestshape);
            var mseerrort = loss.forward(outputsz, data.ztest);
            Console.WriteLine(" MSE Test" + mseerrort.item<float>());

            string outputDir = System.IO.Path.Combine(projectDir, "VAE7TestOutputs");
            System.IO.Directory.CreateDirectory(outputDir);

            for (int p = 0; p < zout.shape[0]; p++)
            {
                Console.WriteLine("Latent mean " + meanvalsz[p].ToString()); Console.WriteLine(meanvalsz[p].ToString(torch.numpy));
                Console.WriteLine("Latent var" + logvarvalsz[p].ToString()); Console.WriteLine(logvarvalsz[p].ToString(torch.numpy));
                MCToolkit.SaveImage(System.IO.Path.Combine(outputDir, "I" + p + ".bmp"), zout[p]);
            }
        }
    }
}