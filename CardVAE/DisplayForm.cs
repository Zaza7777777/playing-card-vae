using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;

namespace CardVAE
{
    public class DisplayForm : Form
    {
        private PictureBox pictureBox;
        private HScrollBar[] scrollBars = new HScrollBar[3];
        private Label label;
        bool scrolled = false;
        private VAEDecoder decoder;
        ImageDataLoaderSmallAces data;
        int NrLatent = 3;

        public DisplayForm()
        {
            data = new ImageDataLoaderSmallAces();
            decoder = new VAEDecoder(NrLatent);
            if (!File.Exists("VAETestDecoder.mc"))
            {
                MessageBox.Show("No trained model found. Run: dotnet run -- train", "Card VAE");
                Environment.Exit(1);
            }
            decoder.load("VAETestDecoder.mc");

            this.Text = "Card VAE latent space explorer";
            this.Size = new System.Drawing.Size(800, 610);

            pictureBox = new PictureBox
            {
                SizeMode = PictureBoxSizeMode.Zoom,
                Location = new Point(10, 10),
                Size = new System.Drawing.Size(760, 400)
            };
            this.Controls.Add(pictureBox);

            for (int i = 0; i < scrollBars.Length; i++)
            {
                scrollBars[i] = new HScrollBar
                {
                    Location = new Point(10, 420 + i * 30),
                    Size = new System.Drawing.Size(760, 20),
                    Minimum = -1000,
                    Maximum = 1000,
                    Value = 0
                };
                scrollBars[i].ValueChanged += VScrollBar1_ValueChanged;
                scrollBars[i].MouseCaptureChanged += Form_MouseUp;
                this.Controls.Add(scrollBars[i]);
            }

            label = new System.Windows.Forms.Label
            {
                Text = "Latent Vector: 0.0  0.0  0.0",
                Location = new Point(10, 540),
                Size = new System.Drawing.Size(760, 30)
            };
            this.Controls.Add(label);
        }

        private void Form_MouseUp(object sender, EventArgs e)
        {
            float[] latent = new float[NrLatent];
            for (int i = 0; i < latent.Length; i++)
            {
                latent[i] = scrollBars[i].Value / 10.0f;
            }
            var latentTensor = torch.from_array(latent).reshape(1, NrLatent);
            var output = decoder.forward(latentTensor);
            output = output.reshape(3, data.IWidth, data.IHeight);
            Bitmap bm = MCToolkit.MakeImage(output);
            pictureBox.Image = bm;
        }

        private void VScrollBar1_ValueChanged(object sender, EventArgs e)
        {
            scrolled = true;
            label.Text = "Latent Vector: ";
            for (int i = 0; i < scrollBars.Length; i++)
            {
                label.Text = label.Text + "  " + scrollBars[i].Value / 10.0f;
            }
        }
    }
}