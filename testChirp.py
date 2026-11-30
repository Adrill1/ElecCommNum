import numpy as np
import matplotlib.pyplot as plt

SF = 7
M = 2**SF

with open("imageS.bmp", "rb") as file:
    data = file.read()

print(len(data), "octets")  # envoyer RF

with open("imageRecue.bmp", "wb") as file2:
    file2.write(data)


def single_chirp(inputValue, f0, Bandwidth, SymbolPeriod, fe):
    nbEchantillons = int(round(fe * SymbolPeriod))
    chirpRate = Bandwidth / SymbolPeriod                     # Hz/s
    offset = inputValue * Bandwidth / M                      # 156,25 Hz par unité de symbole
    print("offset: ", offset, "Hz, chirpRate: ", chirpRate, "Hz/s")
    t = np.arange(nbEchantillons) / fe
    f = (f0 - Bandwidth / 2) + offset + chirpRate * t        # départ à f0 - BW/2 + décalage
    f = np.where(f >= f0 + Bandwidth / 2, f - Bandwidth, f)   # repli en haut de bande
    phase = 2 * np.pi * np.cumsum(f) / fe                    # phase = intégrale de f
    return np.exp(1j * phase), f


fe = 1e6
res, freqs = single_chirp(30, 15e3, 20e3, 6.4e-3, fe)

N = len(res)
t = np.arange(N) / fe

X = np.fft.fftshift(np.fft.fft(res)) / N
fx = np.fft.fftshift(np.fft.fftfreq(N, d=1 / fe))

plt.plot(fx / 1e3, np.abs(X))
plt.xlim(0, 40)
plt.xlabel("Frequency (kHz)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

plt.plot(t * 1e3, res.real, label="I")
plt.plot(t * 1e3, res.imag, label="Q")
plt.xlabel("Time (ms)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.show()

plt.plot(t * 1e3, freqs / 1e3)
plt.xlabel("Time (ms)")
plt.ylabel("Freq (kHz)")
plt.grid(True)
plt.show()
