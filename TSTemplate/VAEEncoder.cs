using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;

using static TorchSharp.torch;

namespace TSTemplate
{
    // (Tensor, Tensor) because this gotta produce logvar and mean value
    public class VAEEncoder : nn.Module<Tensor, (Tensor, Tensor)>
    {
        private nn.Module<Tensor, Tensor> con1;
        private nn.Module<Tensor, Tensor> con2;
        private nn.Module<Tensor, Tensor> con3;
        //out desire.
        private nn.Module<Tensor, Tensor> lin1;
        private nn.Module<Tensor, Tensor> lin2; 

        public VAEEncoder(int NrLatent) : base(nameof(VAEEncoder))
        {
            // Input 3x100x100, all images are supposed to be like so 
            //channels from 3 to 64 for now
            con1 = nn.Conv2d(3, 16, kernel_size: 4, stride: 2, padding: 1);  
            con2 = nn.Conv2d(16, 32, kernel_size: 4, stride: 2, padding: 1); 
            con3 = nn.Conv2d(32, 64, kernel_size: 5, stride: 5); 
            //outs that we desire here
            lin1 = nn.Linear(64 * 5 * 5, NrLatent);  // mean
            lin2 = nn.Linear(64 * 5 * 5, NrLatent);  // logvar
            RegisterComponents();
        }

        public override (Tensor, Tensor) forward(Tensor input)
        {
            var y = nn.functional.leaky_relu(con1.forward(input));
            y = nn.functional.leaky_relu(con2.forward(y));
            y = nn.functional.leaky_relu(con3.forward(y));
            y = torch.flatten(y, start_dim: 1);
            var meanvals = lin1.forward(y);
            var logvarvals = lin2.forward(y);
            return (meanvals, logvarvals);
        }
    }
}