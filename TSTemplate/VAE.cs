using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;

namespace TSTemplate
{
    public class VAE : nn.Module<Tensor, (Tensor, Tensor, Tensor)>
    {        
        //private int NrHiddenNeurons1 = 1000;
        //private int NrHiddenNeurons2 = 500;
        //not useful

        private nn.Module<Tensor, (Tensor, Tensor)> encoder;
        private nn.Module<Tensor, Tensor> decoder;
        //conv layers do not need to know about the inputs here like linear layers
        // not need know in advance
        public VAE(int NrLatent) : base(nameof(VAE))
        {
            encoder = new VAEEncoder(NrLatent);
            decoder = new VAEDecoder(NrLatent);
            RegisterComponents();
        }

        public override (Tensor, Tensor, Tensor) forward(Tensor input)
        {
            var (meanValues, logvarValues) = encoder.forward(input);
            var stdevValues = torch.exp(0.5 * logvarValues);  //Convert to square root of variance i.e. std dev
            var epsilon = torch.randn_like(stdevValues);  //Gaussian random tensor with same shape as varValues
            var latent = meanValues + stdevValues * epsilon; // Reparameterization trick
            var output = decoder.forward(latent);
            return (output, meanValues, logvarValues);
        }

        public void saveVAE(String filename)
        {
            encoder.save(filename + "Encoder.mc");
            decoder.save(filename + "Decoder.mc");
        }

        public void loadVAE(String filename)
        {
            encoder.load(filename + "Encoder.mc");
            decoder.load(filename + "Decoder.mc");
        }
    }
}
