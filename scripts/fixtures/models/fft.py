"""Reference outputs of numpy.fft for src/timeseries/fft.ts."""
import numpy as np

from common import save


def generate():
    rng = np.random.RandomState(0)
    cases = []
    for n in [1, 2, 3, 4, 5, 7, 8, 16, 17, 30, 64, 97, 100, 128, 199, 256, 300, 1000]:
        re = rng.randn(n)
        im = rng.randn(n)
        z = re + 1j * im
        F = np.fft.fft(z)
        Fi = np.fft.ifft(z)
        Fr = np.fft.fft(re)
        # rfft with padding and truncation
        pad = n + 5
        trunc = max(1, n - 1)
        R = np.fft.rfft(re)
        Rpad = np.fft.rfft(re, pad)
        Rtrunc = np.fft.rfft(re, trunc)
        # irfft of the rfft, with the default and an explicit odd length
        back = np.fft.irfft(R, n) if n > 1 else np.fft.irfft(R, 1)
        Rre, Rim = rng.randn(len(R)), rng.randn(len(R))
        irr = np.fft.irfft(Rre + 1j * Rim, 2 * n + 1)
        cases.append(dict(
            n=n, re=re, im=im,
            fft_re=F.real, fft_im=F.imag,
            ifft_re=Fi.real, ifft_im=Fi.imag,
            fftreal_re=Fr.real, fftreal_im=Fr.imag,
            rfft_re=R.real, rfft_im=R.imag,
            pad=pad, rfft_pad_re=Rpad.real, rfft_pad_im=Rpad.imag,
            trunc=trunc, rfft_trunc_re=Rtrunc.real, rfft_trunc_im=Rtrunc.imag,
            irfft_back=back,
            rand_re=Rre, rand_im=Rim, irfft_odd=irr,
        ))
    save("fft", cases=cases)
