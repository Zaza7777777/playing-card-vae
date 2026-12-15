using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static System.Reflection.Metadata.BlobBuilder;
using static TorchSharp.torch;

namespace CardVAE
{
    public class ImageDataLoaderSmallAces
    {
        public torch.Tensor z;          //Training set inputs
        public torch.Tensor t;          //Training set expected outputs
        public torch.Tensor ztest;      //Test set inputs
        public torch.Tensor ttest;      //Test set expected outputs

        public int IWidth = 100;
        public int IHeight = 100;
        public int NrClasses = 4;
        public int TrainSetSize = 0;
        public int TestSetSize = 40;

        public void LoadAndSave()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string projectDir = System.IO.Path.GetFullPath(System.IO.Path.Combine(baseDir, "..", "..", ".."));
            String[] classFolders = new String[] {
        System.IO.Path.Combine(projectDir, "SmallAces", "SmallAC"),
        System.IO.Path.Combine(projectDir, "SmallAces", "SmallAD"),
        System.IO.Path.Combine(projectDir, "SmallAces", "SmallAH"),
        System.IO.Path.Combine(projectDir, "SmallAces", "SmallAS")
    };

            for (int i = 0; i < NrClasses; i++)
            {
                String[] files = Directory.GetFiles(classFolders[i]);
                TrainSetSize += files.Length;
            }
            TrainSetSize -= TestSetSize;
            z = torch.empty(TrainSetSize, 3, IWidth, IHeight);
            t = torch.empty(TrainSetSize, NrClasses);
            ztest = torch.empty(TestSetSize, 3, IWidth, IHeight);
            ttest = torch.empty(TestSetSize, NrClasses);

            int zindex = 0;
            int tindex = 0;
            for (int i = 0; i < NrClasses; i++)
            {
                String[] files = Directory.GetFiles(classFolders[i]);
                int NrTrainImages = files.Length - (TestSetSize / NrClasses);

                for (int p = 0; p < NrTrainImages; p++)
                {
                    z[zindex] = MCToolkit.LoadImage(files[p], IWidth, IHeight);

                    var ttemp = torch.zeros(NrClasses);
                    ttemp[i] = 1.0f;
                    t[zindex] = ttemp;

                    zindex++;
                }

                for (int p = NrTrainImages; p < files.Length; p++)
                {
                    ztest[tindex] = MCToolkit.LoadImage(files[p], IWidth, IHeight);

                    var ttemp = torch.zeros(NrClasses);
                    ttemp[i] = 1.0f;
                    ttest[tindex] = ttemp;

                    tindex++;
                }
            }
            torch.save(z, "ZDataSA");
            torch.save(t, "TDataSA");
            torch.save(ztest, "ZTDataSA");
            torch.save(ttest, "TTDataSA");
        }

        public void LoadFromSaved()
        {
            // First run: build the tensors from the images
            if (!File.Exists("ZDataSA")) { LoadAndSave(); return; }

            z = torch.load("ZDataSA");
            t = torch.load("TDataSA");
            ztest = torch.load("ZTDataSA");
            ttest = torch.load("TTDataSA");
        }
    }
}

