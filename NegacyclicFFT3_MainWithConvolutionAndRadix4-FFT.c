// NegacyclicFFT3_MainWithConvolutionAndRadix4-FFT.c
// like Negacyclic2_MainWithConvolution.c but uses an efficient Radix-4 FFT.
// // The Radix-4 FFT uses a precalculated sin/cos look-up table, ..
// ... and is ~20% faster than an equivalent Radix-2 FFT.
// The example main() convolves two real input signals by perfoming a negacyclic FFT on each ..
// ... then point multiplying the resuls, and reverse transforming.
// Requires about half memory and time of a standard FFT convolution
// set variable 'roundToInteger to be 1 in Type2FoldedComplex_to_Coef() if convolving integers
// compile with -O2 -lm (e.g. gcc -O2 NegacyclicFFT3_MainWithConvolutionAndRadix4-FFT.c -lm)
// MIT licensed

// The negacyclic folding and 'twisting' methods come from R. Crandall;Integer convolution via split-radix Galois transform;
// ..  1999; [Online] Available at: https://www.reed.edu/physics/faculty/crandall/papers/confgt.pdf.

// Pete Olley, 2026

#include <stdio.h>
#include <stdint.h>
#include <complex.h>
#include <stdlib.h>
#include <math.h>
#define PI 3.1415926535897932384626

// declarations
void ConvolutionFFT(double complex *A, double complex *B, int64_t NFFT, double complex *C);               // point-by-point multiplication
void Coef_to_Type2FoldedComplex(double complex *ComplexCoef, double *Coef, int64_t Nby2, int64_t Length); // folds input to half length
void Type2FoldedComplex_to_Coef(double complex *ComplexCoef, double *Coef, int64_t Nby2, int64_t Length); // unfolds to full length
void Radix4RecursiveFFT(double complex *OmegaFFT, double complex *x, double complex *FFT, uint64_t N, int64_t direction, uint64_t Step);// radix-4 FFT

// .. and handy utilities, just for demo
void fft_double_print(double *d_in, int64_t N);                         // utlity for printing arrays of doubles
void fft_complex_print(double complex *C_in, int64_t N);                // utility for printing arrays of complex
uint64_t nextPrime(uint64_t currentPrime);                              // utility to find next prime

// global, to estimate worst error from convolution of integers..
// ... mustn't exceed 0.25, though 0.15 is safer
double FFTSquareWorstError = -0.00001;

int main()
{
    // size of input arrays
    uint64_t N = 16; // can be any 2^k (this demo needs at least 16 (= 2^4)). Try with e.g. N=1048576 to assess speed
    // half-size array used by negacyclic FFTs
    int64_t Nby2 = N / 2;

    double *CoefA = (double *)calloc(N, sizeof(double));
    double *CoefB = (double *)calloc(N, sizeof(double));


    // for half length negacyclic FFT convolution
    // input complex arrays
    double complex *fftA = (double complex *)calloc(Nby2, sizeof(double complex));
    double complex *fftB = (double complex *)calloc(Nby2, sizeof(double complex));
    double complex *fftC = (double complex *)calloc(Nby2, sizeof(double complex));
    // and for output complex arrays
    double complex *fftAdash = (double complex *)calloc(Nby2, sizeof(double complex));
    double complex *fftBdash = (double complex *)calloc(Nby2, sizeof(double complex));
    double complex *fftCdash = (double complex *)calloc(Nby2, sizeof(double complex));
    // full width for answer
    double *CoefCdash = (double *)calloc(N, sizeof(double));

    // and for sin/cos tables - note N/4 i.e. half of input (N/2) for radix 4 routine
    double complex *OmegaFFT = (double complex *)malloc(Nby2/2  * sizeof(double complex));
  
    // generate sin/cos look-up tables for Nby2 FFT input
    double Step = 2. * PI / (double)Nby2;
    for (uint64_t i = 0; i < Nby2/2 ; i++)
      OmegaFFT[i] = cexp(I * Step * (double)i);

    // for a first principles convolution, for comparison
    double *ManualConv = (double *)calloc(N, sizeof(double));

    uint64_t ii;

    // set up initial (input) arrays for convolution.
    // Note input lengths must add to be N-1, or less, else it'll overflow
    int64_t LengthA = 11;
    int64_t LengthB = 4;

    // using primes, just to reduce chances of 'coincidences' hiding problems
    CoefA[0] = 2.;
    CoefB[0] = 100.;
    for (ii = 1; ii < (LengthA); ++ii)
    {
        CoefA[ii] = nextPrime((uint64_t)CoefA[ii - 1]);
    }
    for (ii = 1; ii < (LengthB); ++ii)
    {
        CoefB[ii] = nextPrime((uint64_t)CoefB[ii - 1] / 2);
    }

    printf("\n First 16 of inputs A and B for convolving:\n");
    fft_double_print(CoefA, 16);
    fft_double_print(CoefB, 16);

    printf("\n performing negacyclic FFT convolution of inputs of max length %ld, using radix-4 FFT",N);
    fflush(stdout);
    // negacyclic FFT convolution begins here: fold first
    Coef_to_Type2FoldedComplex((double complex *)fftA, CoefA, Nby2, LengthA);
    Coef_to_Type2FoldedComplex((double complex *)fftB, CoefB, Nby2, LengthB);

    // put a 'twist' in, based on multiples of the "primitive M-th root of i" ("M"=Nby2, here)
    // hence primitive root is exp(I x pi/(2 x Nby2)), from de Moivre
    double complex tmpC;
    double piMult = 0.5;
    for (ii = 0; ii < Nby2; ++ii)
    {
        tmpC = cexp(I * piMult * PI * ii / (Nby2));
        fftA[ii] = fftA[ii] * tmpC;
        fftB[ii] = fftB[ii] * tmpC;
    }

    // half width  forward transforms, results in the 'dash' arrays
    Radix4RecursiveFFT(OmegaFFT, fftA, fftAdash, Nby2, 1, 1);
    Radix4RecursiveFFT(OmegaFFT, fftB, fftBdash, Nby2, 1, 1);

    //  basic conv-mult, result in fftCdash
    ConvolutionFFT(fftAdash, fftBdash, Nby2, fftCdash);

    // reverse transform
    Radix4RecursiveFFT(OmegaFFT, fftCdash, fftC, Nby2, -1, 1);

    // twist back (notice the '-')
    for (ii = 0; ii < Nby2; ++ii)
    {
        tmpC = cexp(-I * piMult * PI * ii / (Nby2));
        fftC[ii] = fftC[ii] * tmpC;
    }

    // and un-fold
    int64_t LengthC = LengthA + LengthB + 1;
    Type2FoldedComplex_to_Coef((double complex *)fftC, CoefCdash, Nby2, LengthC);

    printf("\n First 16 of result with *negacyclic FFT* convolution (done with half width FFTs)\n");
    fft_double_print(CoefCdash, 16);

    // negacyclic convolution complete

    // manual convolution to compare
    for (uint64_t ii = 0; ii < LengthA; ++ii)
    {
        for (uint64_t jj = 0; jj < LengthB; ++jj)
        {
            ManualConv[ii + jj] += CoefA[ii] * CoefB[jj];
        }
    }
    printf("\n First 16 of result with *manual* convolution, for definitive check\n");
    fft_double_print(ManualConv, 16);
    // find the biggest difference between convolution using negacyclic FFT and (slow) manual convolution
    double dif, maxdif = 0.;
    for (uint64_t ii = 0; ii < LengthC; ++ii)
    {
        dif = ManualConv[ii] - CoefCdash[ii];

        if (dif > maxdif)
            maxdif = dif;
    }

    printf("\n Max difference compared with manual convolution = %e\n", maxdif);

    if (FFTSquareWorstError > 0.0) // only relevant if dealing with integers 
    {
        printf("\n maximum error from FFT conv process = %e", FFTSquareWorstError);
        printf("\n (appears to have gone fine if below about 0.25)\n");
    }

} // end main

// straightforward point-by-point multiplication of complex numbers
void ConvolutionFFT(double complex *A, double complex *B, int64_t NFFT, double complex *C)
{
    int64_t i;

    for (i = 0; i < NFFT; i++)
    {
        C[i] = A[i] * B[i];
    }
}

// converts from a line of reals to a complex of "Type 2" form
// for Type 2, Z[k] = x[k] + i x[N/2+k]
void Coef_to_Type2FoldedComplex(double complex *ComplexCoef, double *Coef, int64_t Nby2, int64_t Length)
{
    uint64_t ii;
    // zero all first
    for (ii = 0; ii < Nby2; ++ii)
    {
        ComplexCoef[ii] = CMPLX(0., 0.);
    }

    uint64_t end = Nby2;
    if (Length < end)
        end = Length;

    for (ii = 0; ii < end; ++ii)
        ComplexCoef[ii] = CMPLX(Coef[ii], 0.);

    // any more go in imaginary part
    if (Length > Nby2)
    {
        for (ii = Nby2; ii < Length; ++ii)
            ComplexCoef[ii - Nby2] += CMPLX(0., Coef[ii]);
    }
    return;
} // end ()

// converts from "Type 2" folded coplex representation to straight Reals
// for Type 2, Z[k] = x[k] + i x[N/2+k]
// change roundToInteger to 1 if using for 'bignum' multiplication
void Type2FoldedComplex_to_Coef(double complex *ComplexCoef, double *Coef, int64_t Nby2, int64_t Length)
{
    uint64_t ii;
    double tmp;
    double invNFFT = 1.0 / (double)Nby2;

    int64_t end = Length;
    if (Nby2 < end)
        end = Nby2;

    int roundToInteger = 0; // use 1 to round to nearest integer

    if (roundToInteger == 1) // rounds to nearest integer, useful for 'bignum' integer multiplication
    {
        for (ii = 0; ii < end; ++ii)
        {
            tmp = invNFFT * creal(ComplexCoef[ii]);
            Coef[ii] = floor(0.5 + tmp); // round to nearest
            double sqrErr = (tmp - Coef[ii]) * (tmp - Coef[ii]);
            if (sqrErr > FFTSquareWorstError)
                FFTSquareWorstError = sqrErr;
        }
        if (Length > Nby2)
        {
            for (ii = Nby2; ii < Length; ++ii)
            {
                tmp = invNFFT * cimag(ComplexCoef[ii - Nby2]);
                Coef[ii] = floor(0.5 + tmp); // round to nearest
                double sqrErr = (tmp - Coef[ii]) * (tmp - Coef[ii]);
                if (sqrErr > FFTSquareWorstError)
                    FFTSquareWorstError = sqrErr;
            }
        }
    }
    else // ordinary, without rounding to nearest integer
    {
        for (ii = 0; ii < end; ++ii)
            Coef[ii] = invNFFT * creal(ComplexCoef[ii]);

        if (Length > Nby2)
        {
            for (ii = Nby2; ii < Length; ++ii)
                Coef[ii] = invNFFT * cimag(ComplexCoef[ii - Nby2]);
        }
    }
    return;
} // end()

// Radix-4 FFT, works for any N=2^k (as it includes a basecase for N=2)
// uses adaptation of the efficient array-stepping method used in the Radix-2 FFT from Xavier Gourdon (http://xavier.gourdon.free.fr/Constants/constants.html)
void Radix4RecursiveFFT(double complex *OmegaFFT, double complex *x, double complex *FFT, uint64_t N, int64_t direction, uint64_t Step)
{
  // basecase, for N=4
  if (N == 4)
  {
    uint64_t _2xStep = Step << 1;
    uint64_t _3xStep = _2xStep + Step;
    double complex abp = x[0] + x[_2xStep];
    double complex cdp = x[Step] + x[_3xStep];
    double complex icdm = I * (x[Step] - x[_3xStep]);
    double complex abm = (x[0] - x[_2xStep]);

    // reverse tmpc for inverse transform
    if (direction < 0)
      icdm = -icdm;

    FFT[0] = abp + cdp;
    FFT[1] = icdm + abm;
    FFT[2] = abp - cdp;
    FFT[3] = abm - icdm;
    return;
  }

  // catching odd powers of 2 (ie if original Length = 2 * (4^k) ) with basecase for N=2
  if (N == 2)
  {
    FFT[0] = x[0] + x[Step];
    FFT[1] = x[0] - x[Step];
    return;
  }

  // n=1 case not needed, line kept as a reminder
  // if(N==1){ FFT[0] = x[0]; return; }

  // divide by 4
  uint64_t sub_n = N / 4;

  // Split input into 4 parts
  double complex *X_0;
  double complex *X_1;
  double complex *X_2;
  double complex *X_3;

  X_0 = x;
  X_1 = x + Step;
  X_2 = x + (Step << 1);
  X_3 = x + (Step << 1) + Step;

  // FFT for the 4 parts
  double complex *FFT_0 = FFT;
  double complex *FFT_1 = FFT + sub_n;
  double complex *FFT_2 = FFT + (sub_n << 1);
  double complex *FFT_3 = FFT + 3 * sub_n;

  Radix4RecursiveFFT(OmegaFFT, X_0, FFT_0, sub_n, direction, Step * 4);
  Radix4RecursiveFFT(OmegaFFT, X_1, FFT_1, sub_n, direction, Step * 4);
  Radix4RecursiveFFT(OmegaFFT, X_2, FFT_2, sub_n, direction, Step * 4);
  Radix4RecursiveFFT(OmegaFFT, X_3, FFT_3, sub_n, direction, Step * 4);

  // Combine FFT for the 4 parts: first get half-length of original input
  uint64_t N0by2 = (N * Step) >> 1;

  for (uint64_t k = 0; k < sub_n; k++)
  {
    uint64_t i1, i2, i3;
    double complex omega_1r, omega_2r, omega_3r;
    if (direction > 0)
    {
      //  getting 'twiddle factors' avoiding 'proper' multiplications
      //  1*k term
      i1 = k * Step;
      omega_1r = OmegaFFT[i1];
      // 2*k term, avoiding proper mults
      i2 = (i1 << 1);
      omega_2r = OmegaFFT[i2];
      // 3*k term, avoiding proper mults.
      i3 = i1 + i2;
      // i3 can exceed pi rads (N0by2 in index terms), so:
      if (i3 > N0by2)
      {
        // either move back 90 degrees (N0by2/2), and multiply by 'I' ..
        // or move back 180 degs (N0by2), and multply by i^2 = -1; 2nd option chosen as possibly faster
        i3 -= N0by2;
        omega_3r = -OmegaFFT[i3];
      }
      else
        omega_3r = OmegaFFT[i3];
    }
    else
    {
      i1 = k * Step;
      omega_1r = conj(OmegaFFT[i1]);
      i2 = (i1 << 1);
      omega_2r = conj(OmegaFFT[i2]);
      i3 = i1 + i2;
      if (i3 > N0by2)
      {
        i3 -= N0by2;
        omega_3r = -conj(OmegaFFT[i3]);
      }
      else
        omega_3r = conj(OmegaFFT[i3]);
    }

    double complex tmp_a, tmp_b, tmp_c, tmp_d;
    double complex tmp_apb, tmp_amb;
    double complex tmp_cpd, tmp_Icmd;

    tmp_a = FFT_0[k];
    tmp_b = FFT_2[k] * omega_2r;
    tmp_c = FFT_1[k] * omega_1r;
    tmp_d = FFT_3[k] * omega_3r;

    tmp_apb = tmp_a + tmp_b;
    tmp_amb = tmp_a - tmp_b;

    tmp_cpd = tmp_c + tmp_d;
    tmp_Icmd = I * (tmp_c - tmp_d);

    if (direction < 0)
      tmp_Icmd = -tmp_Icmd;

    FFT[k] = tmp_apb + tmp_cpd;
    FFT[k + sub_n] = tmp_amb + tmp_Icmd;
    FFT[k + 2 * sub_n] = -tmp_cpd + tmp_apb;
    FFT[k + 3 * sub_n] = -tmp_Icmd + tmp_amb;
  }
}

// ** UTILITY ROUTINES **, just included for demo
// prints first N of an array of doubles
void fft_double_print(double *d_in, int64_t N)
{
    printf("\n[");
    for (int64_t ii = 0; ii < N; ++ii)
    {
        printf(" (%.4e ),", (d_in[ii]));
    }
    printf("]\n");
}

// prints first N of a complex array
void fft_complex_print(double complex *C_in, int64_t N)
{
    printf("\n[");
    for (int64_t ii = 0; ii < N; ++ii)
    {
        printf(" (%.4e + %.4ei),", creal(C_in[ii]), cimag(C_in[ii]));
    }
    printf("]\n");
}


// gets the prime after the number sent
uint64_t nextPrime(uint64_t currentPrime)
{
    uint64_t nextTry;
    if (currentPrime < 2)
    {
        return (2);
    }
    if (currentPrime == 2)
    {
        return (3);
    } // else 2 returns 1..
    if (currentPrime % 2 == 0)
    {
        nextTry = currentPrime + 1;
    }
    else
    {
        nextTry = currentPrime + 2;
    }

    while (1)
    {
        uint64_t primeFlag = 1; // initial assumption of prime
        if (nextTry % 2 == 0)
        {
            primeFlag = 0; // not prime
        }
        if (primeFlag == 1)
        { // test the odd numbers, to the sqrt point
            uint64_t sqrtp1 = (uint64_t)(sqrt((double)nextTry + 0.5) + 1);
            for (uint64_t ii = 3; ii <= sqrtp1; ii = ii + 2)
            {
                if (nextTry % ii == 0)
                {
                    primeFlag = 0;
                    break;
                }
            } // end for
        }
        if (primeFlag == 1) // have a prime
        {
            break; // job done
        }
        ++nextTry; // else try next one
    } // end while 1
    return (nextTry);
}
