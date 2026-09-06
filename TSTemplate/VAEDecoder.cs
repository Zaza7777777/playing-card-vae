using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch; //needed to get nn in

namespace TSTemplate
{
    //only 1 output so can't use (Tensor, Tensor)
    public class VAEDecoder : nn.Module<Tensor, Tensor>
    {

        private nn.Module<Tensor, Tensor> decon1;
        private nn.Module<Tensor, Tensor> decon2;
        private nn.Module<Tensor, Tensor> decon3;

        private nn.Module<Tensor, Tensor> lin1;
        //private nn.Module<Tensor, Tensor> lin2; -> useless over here

        public VAEDecoder(int NrLatent) : base(nameof(VAEDecoder))
        {
            //need to flip the input and output over here
            lin1 = nn.Linear(NrLatent, 64 * 5 * 5);  

            //have to go backwards from the 64


            
            
            decon1 = nn.ConvTranspose2d(64, 32, kernel_size: 5, stride: 5);
            decon2 = nn.ConvTranspose2d(32, 16, kernel_size: 4, stride: 2, padding: 1);
            decon3 = nn.ConvTranspose2d(16, 3, kernel_size: 4, stride: 2, padding: 1);

            RegisterComponents();

        }

        //-1 means, to figure out the number it's self not other way.
        public override Tensor forward(Tensor input)
        {
            var y = nn.functional.leaky_relu(lin1.forward(input));
            y = y.reshape(-1, 64, 5, 5);
            y = nn.functional.leaky_relu(decon1.forward(y));
            y = nn.functional.leaky_relu(decon2.forward(y));
            return nn.functional.sigmoid(decon3.forward(y));
        }


    }
}
