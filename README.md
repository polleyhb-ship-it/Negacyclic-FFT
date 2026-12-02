# Negacyclic-FFT
Codes for negacyclic FFT, good for fast FFT-based convolution or FFT-based multiplication

A negacyclic FFT allows FFT-based convolution or 'bignum' multiplication in about half the time and memory needed by ordinary FFT. 
It uses the array folding and twisting method of Crandall, 1999 (full reference and details in attached guide "Fast Fourier Transform Multiplication - a learner's log.pdf").

Compile each example file with -O2 -lm (e.g. "gcc -O2 NegacyclicFFT1_basicMain.c -lm").

**NegacyclicFFT1_basicMain.c** performs a forward then reverse negacyclic FFT to get back to the original input.

**NegacyclicFFT2_MainWithConvolution.c** performs a negacyclic convolution of two inputs. For comparison, the same convolution is performed using 'manual' (classical or 'longhand') convolution, and also using the ordinary FFT convolution method.

**NegacyclicFFT3_MainWithConvolutionAndRadix4-FFT.c** performs the negacyclic convolution but using a faster Radix-4 FFT. Again the manual convolution is produced for verification.
