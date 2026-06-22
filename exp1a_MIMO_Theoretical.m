clc;
close all;
clear all;

SNR_dB = -30:2:60;
SNR = 10.^(SNR_dB/10);
r1 = 2;
r2 = 32;
t = 2;
% MIMO
L = r1-t+1;
lambda = sqrt((SNR)./(2+SNR));
loop_term = zeros(size(SNR));
for l=0:L-1
    loop_term = (loop_term) + ((nchoosek(L+l-1,l))*(((1+lambda)/2).^l));
end
BER_MIMO_Theory = (((1-lambda)/2).^L).*(loop_term);
semilogy(SNR_dB,BER_MIMO_Theory,'o-');
xlabel('SNR (dB)'); ylabel('BER'); grid on;
legend ('MIMO Theory');
title('BER for Multi-Antenna System');
ylim([10^-7 10]);