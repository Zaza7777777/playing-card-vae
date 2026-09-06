using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;

namespace TSTemplate
{
    public class Program
    {
        //static void Main(string[] args)
        //{
        //    var loader = new ImageDataLoaderSmallAces();
        //    loader.LoadAndSave();
        //    Console.WriteLine("Data loaded and saved successfully!");
        //    Console.WriteLine($"Train set size: {loader.TrainSetSize}, Test set size: {loader.TestSetSize}");
        //}



        static void Main(string[] args)
        {
            //new Demo8();
            Application.Run(new DisplayForm());
        }


        //static void Main(string[] args)
        //{
        //    new Demo8();
        //}
    }
}
