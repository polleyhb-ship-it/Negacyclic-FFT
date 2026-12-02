// NegacyclicFFT1_basicMain.c
// perfoms a negacyclic FFT on a real input signal (with required 'folding' and 'twisting'), ..
// ... then reverse FFTs to get original result
// compile with -O2 -lm (e.g. gcc -O2 NegacyclicFFT1_basicMain.c -lm)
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

// handy utilities, just for demo
void fft_complex_print(double complex *C_in, int64_t N);                // utility for printing arrays of complex
void Fft_transformRadix2(double complex vec[], size_t n, int64_t dirn); // self-contained FFT, useful for checking

// global, only used to estimate worst error in 'bignum' multiplication 
double FFTSquareWorstError = 0.;

int main()
{
    // size of input arrays
    uint64_t N = 1024; // can be any 2^k (demo needs at least 16 (= 2^4))
    // half-size array used by negacyclic FFTs
    int64_t Nby2 = N / 2;

    // array for input 'signal' - full length
    double *input = (double *)calloc(N, sizeof(double));
   // array for negacyclic FFT - half length
    double complex *fftA = (double complex *)calloc(Nby2, sizeof(double complex));

    // generate an input - a saw-tooth using modulo 7
    uint64_t ii;
    for (uint64_t i = 0; i < N; i++)
        input[i] = i % 7;

    // print a few of the input values
    printf("\n first 10 of input are:\n");
    for (int i = 0; i < 10; i++)
        printf("%f \n", creal(input[i]));

    printf("\n performing negacyclic FFT of %ld points, then reversing to obtain original",N);

    // negacyclic FFT convolution starts here
    // put real input into half length complex array, using both real and imaginary parts for storage
    Coef_to_Type2FoldedComplex(fftA, input, Nby2, N);

    // put a 'twist' in - Note this is (only) necessary when convolving with a 2nd input
    double complex tmpC;
    double piMult = 0.5;
    for (ii = 0; ii < Nby2; ++ii)
    {
        tmpC = cexp(I * piMult * PI * ii / (Nby2));
        fftA[ii] = fftA[ii] * tmpC;
    }
    // .. the 'twist' is based on multiples of the "primitive M-th root of i" ("M"=Nby2, here)
    // hence primitive root is exp(I x pi/(2 x Nby2)), from de Moivre

    // half width  transform
    Fft_transformRadix2(fftA, Nby2, 1);

    printf("\n first 10 of negacyclic FFT are:\n");
    for (int i = 0; i < 10; i++)
        printf("%f + %fi\n", creal(fftA[i]), cimag(fftA[i]));

    // reverse transform
    Fft_transformRadix2(fftA, Nby2, -1);

    // twist back (notice the '-')
    for (ii = 0; ii < Nby2; ++ii)
    {
        tmpC = cexp(-I * piMult * PI * ii / (Nby2));
        fftA[ii] = fftA[ii] * tmpC;
    }

    // and un-fold - note that this routine also does the normalisation 
    Type2FoldedComplex_to_Coef(fftA, input, Nby2, N);

    // negacyclic convolution complete

    printf("\n Result with *negacyclic FFT* transform and reverse(done with half width FFTs)");
    printf("\n first 10  are:\n");
    for (int i = 0; i < 10; i++)
        printf("%f \n", creal(input[i]));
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

// ** UTILITY ROUTINES **, just included for demo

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


