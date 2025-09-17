import torch.nn.functional as F
from torch import nn
import torch
import pandas 


class ResidualDownSamplingBlock(nn.Module):
    def __init__(self, in_chanels, out_channels, stride, kernel_size=4):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_chanels, out_channels, kernel_size=kernel_size, padding="same"
        )
        
        self.bn1 = nn.BatchNorm1d(out_channels)
        # higher stride means output is of a smaller size as we compute at a specific interval instead of computing for each input, meaning output is reduced by a factor
        # of our stride 
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride)
        
        # Skip connection to match dimensions if needed
        self.skip_connection = None
        if in_chanels != out_channels:
            self.skip_connection = nn.Conv1d(in_chanels, out_channels, kernel_size=1, padding="same")
            
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # First convolution
        output = self.conv1(x)
        output = self.bn1(output)
        output = self.relu(output)
        
        # Skip connection - match channels if necessary  
        if self.skip_connection is not None:
            x = self.skip_connection(x)
            
        # Add residual connection
        output = output + x
        
        # Second convolution with stride for downsampling
        output = self.conv2(output)
        return output
    
class DownsamplingNetwork(nn.Module):
    def __init__(self, embedding_dim=128, hidden_dim=64, in_channels=1, initial_mean_pooling_kernel_size=2, strides=[6,6,8,4,2]):
        super().__init__()
        self.layers = nn.ModuleList()
        
        self.mean_pooling = nn.MaxPool1d(kernel_size=initial_mean_pooling_kernel_size)
        
        #creates a series of layers of these residual downsampling blocks and pass in the strides 
        for i in range(len(strides)):
            self.layers.append(ResidualDownSamplingBlock(hidden_dim if i > 0 else in_channels, hidden_dim, strides[i], kernel_size=8,))
            
        # last convolution layer which maps which maps the output into the target embedding size
        self.final_conv = nn.Conv1d(hidden_dim, embedding_dim, kernel_size=4, padding="same")
    
    def forward(self, x):
        
        """
          Mean pooling divides the input into non-overlapping regions (pools) and computes the average value within each region.
          Why Use Mean Pooling for Downsampling?

            1. Dimensionality Reduction

            - Reduces computational load by decreasing data size
            - Essential for processing large inputs efficiently

            2. Translation Invariance

            - Small shifts in input don't dramatically change output
            - Helps model focus on important features rather than exact positions

            3. Noise Reduction

            - Averaging smooths out noise and outliers
            - Provides more stable representations

            4. Feature Summarization

            - Captures general trends in local regions
            - Preserves important information while discarding fine details

            5. Memory Efficiency

            - Significantly reduces memory requirements
            - Enables processing of larger sequences/images
        
        Mean pooling is particularly useful when you want to preserve the overall "energy" or magnitude of the original signal while reducing its size.
        
        """
        print("x shape", x.shape)
        x = self.mean_pooling(x)
        print("mean pooling shape", x.shape)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            print(f"layer {i} shape", x.shape)
        
        x = self.final_conv(x)
        print("final conv shape", x.shape)
        x = x.transpose(1,2)
        print("transpose shape", x.shape)
        return x

if __name__=="__main__":
    batch_size = 2
    input_embedding_dim=1
    seq_len = 237680
    output_embedding_dim = 32
    strides = [2,4,8]
    initial_mean_pooling_kernal_size = 2
    hidden_dim=16
    
    
    downsampling_network = DownsamplingNetwork(embedding_dim=output_embedding_dim,
        hidden_dim=hidden_dim,
        in_channels=input_embedding_dim,
        initial_mean_pooling_kernel_size=initial_mean_pooling_kernal_size,
        strides=strides
    )
        
    
    x = torch.randn(batch_size, 1, seq_len)
    print(downsampling_network(x).shape)
    


