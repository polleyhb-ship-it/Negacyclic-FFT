// NegacyclicFFT2_MainWithConvolution.c
// convolves two real input signals by perfoming a negacyclic FFT on each ..
// ... then point multiplying the resuls, and reverse transforming.
// Requires about half memory and time of a standard FFT convolution
// set variable 'roundToInteger to be 1 in Type2FoldedComplex_to_Coef() if convolving integers
// compile with -O2 -lm (e.g. gcc -O2 NegacyclicFFT2_MainWithConvolution.c -lm)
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

// .. and handy utilities, just for demo
void fft_double_print(double *d_in, int64_t N);                         // utlity for printing arrays of doubles
void fft_complex_print(double complex *C_in, int64_t N);                // utility for printing arrays of complex
void Fft_transformRadix2(double complex vec[], size_t n, int64_t dirn); // self-contained FFT, useful for checking
uint64_t nextPrime(uint64_t currentPrime);                              // utility to find next prime

// global, to estimate worst error from convolution of integers..
// ... mustn't exceed 0.25, though 0.15 is safer
double FFTSquareWorstError = 0.;

int main()
{
    // size of input arrays
    uint64_t N = 16; // can be any 2^k (demo needs at least 16 (= 2^4))
    // half-size array used by negacyclic FFTs
    int64_t Nby2 = N / 2;

    double *CoefA = (double *)calloc(N, sizeof(double));
    double *CoefB = (double *)calloc(N, sizeof(double));
    double *CoefC = (double *)calloc(N, sizeof(double));

    // for full length FFT convolution (done only for comparison)
    double complex *fftA = (double complex *)calloc(N, sizeof(double complex));
    double complex *fftB = (double complex *)calloc(N, sizeof(double complex));
    double complex *fftC = (double complex *)calloc(N, sizeof(double complex));

    // for half length negacyclic FFT convolution
    double complex *fftAdash = (double complex *)calloc(Nby2, sizeof(double complex));
    double complex *fftBdash = (double complex *)calloc(Nby2, sizeof(double complex));
    double complex *fftCdash = (double complex *)calloc(Nby2, sizeof(double complex));
    // full width for answer
    double *CoefCdash = (double *)calloc(N, sizeof(double));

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

    printf("\n inputs A and B for convolving:\n");
    fft_double_print(CoefA, N);
    fft_double_print(CoefB, N);

    // ordinary FFT convolution (not using negacyclic method)
    for (ii = 0; ii < N; ++ii)
    {
        fftA[ii] = CoefA[ii] + 0 * I;
        fftB[ii] = CoefB[ii] + 0 * I;
    }
    // transform both
    Fft_transformRadix2(fftA, N, 1);
    Fft_transformRadix2(fftB, N, 1);
    // point-by-point multiplication, followed by reverse transform of result
    ConvolutionFFT((double complex *)fftA, (double complex *)fftB, N, (double complex *)fftC);
    Fft_transformRadix2(fftC, N, -1);

    // normalise
    for (ii = 0; ii < N; ++ii)
        fftC[ii] = fftC[ii] / N;

    for (ii = 0; ii < N; ++ii)
        CoefC[ii] = creal(fftC[ii]);

    printf("\n Result with ordinary FFT convolution (done with full width FFTs)\n");
    fft_double_print(CoefC, N);
    // ordinary FFT convolution complete

    // negacyclic FFT convolution
    Coef_to_Type2FoldedComplex((double complex *)fftAdash, CoefA, Nby2, LengthA);
    Coef_to_Type2FoldedComplex((double complex *)fftBdash, CoefB, Nby2, LengthB);

    // put a 'twist' in, based on multiples of the "primitive M-th root of i" ("M"=Nby2, here)
    // hence primitive root is exp(I x pi/(2 x Nby2)), from de Moivre
    double complex tmpC;
    double piMult = 0.5;
    for (ii = 0; ii < Nby2; ++ii)
    {
        tmpC = cexp(I * piMult * PI * ii / (Nby2));
        fftAdash[ii] = fftAdash[ii] * tmpC;
        fftBdash[ii] = fftBdash[ii] * tmpC;
    }

    // half width  transforms
    Fft_transformRadix2(fftAdash, Nby2, 1);
    Fft_transformRadix2(fftBdash, Nby2, 1);

    //  basic conv-mult
    ConvolutionFFT((double complex *)fftAdash, (double complex *)fftBdash, Nby2, (double complex *)fftCdash);

    // reverse transform
    Fft_transformRadix2(fftCdash, Nby2, -1);

    // twist back (notice the '-')
    for (ii = 0; ii < Nby2; ++ii)
    {
        tmpC = cexp(-I * piMult * PI * ii / (Nby2));
        fftCdash[ii] = fftCdash[ii] * tmpC;
    }

    // and un-fold
    int64_t LengthC = LengthA + LengthB + 1;
    Type2FoldedComplex_to_Coef((double complex *)fftCdash, CoefCdash, Nby2, LengthC);

    printf("\n Result with *negacyclic FFT* convolution (done with half width FFTs)\n");
    fft_double_print(CoefCdash, N);

    // negacyclic convolution complete

    // manual convolution to compare
    for (uint64_t ii = 0; ii < LengthA; ++ii)
    {
        for (uint64_t jj = 0; jj < LengthB; ++jj)
        {
            ManualConv[ii + jj] += CoefA[ii] * CoefB[jj];
        }
    }
    printf("\n Result with *manual* convolution, for definitive check\n");
    fft_double_print(ManualConv, N);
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

    int roundToInteger = 0; // uses 1 to round to nearest integer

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

// utility for Fft_transformRadix2()
static size_t reverse_bits(size_t val, int width)
{
    size_t result = 0;
    for (int i = 0; i < width; i++, val >>= 1)
        result = (result << 1) | (val & 1U);
    return result;
}
// handy (self-contained) radix-2 FFT from the Nayuki project
void Fft_transformRadix2(double complex vec[], size_t n, int64_t dirn)
{
    // Length variables
    int levels = 0; // Compute levels = floor(log2(n))
    for (size_t temp = n; temp > 1U; temp >>= 1)
        levels++;
    if ((size_t)1U << levels != n)
        return; // n is not a power of 2

    // Trigonometric tables

    double complex *exptable = malloc((n / 2) * sizeof(double complex));

    for (size_t i = 0; i < n / 2; i++)
        exptable[i] = cexp((dirn * 2) * PI * i / n * I);

    // Bit-reversed addressing permutation
    for (size_t i = 0; i < n; i++)
    {
        size_t j = reverse_bits(i, levels);
        if (j > i)
        {
            double complex temp = vec[i];
            vec[i] = vec[j];
            vec[j] = temp;
        }
    }

    // Cooley-Tukey decimation-in-time radix-2 FFT
    for (size_t size = 2; size <= n; size *= 2)
    {
        size_t halfsize = size / 2;
        size_t tablestep = n / size;
        for (size_t i = 0; i < n; i += size)
        {
            for (size_t j = i, k = 0; j < i + halfsize; j++, k += tablestep)
            {
                size_t l = j + halfsize;
                double complex temp = vec[l] * exptable[k];
                vec[l] = vec[j] - temp;
                vec[j] += temp;
            }
        }
        if (size == n) // Prevent overflow in 'size *= 2'
            break;
    }

    free(exptable);
    return;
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
