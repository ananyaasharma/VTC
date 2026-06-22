I = 10.^3;
BER_MIMO_Simulation = zeros(size(SNR));
for j = 1:length(SNR)
    e = 0;
    for i = 1:I
        % Data
        x = rand(t,1) > 0.5;
        x_BPSK = 2*x - 1;
        % channel
        H = sqrt(0.5)*(randn(r1,t) + 1i*randn(r1,t));
        % noise
        n = (sqrt((t)/(2*SNR(j))))*(randn(r1,1) + 1i*randn(r1,1));
        % Received signal
        y = H*x_BPSK + n;
        % ZF Detection
        x_hat = real(pinv(H)*y)>0;
        % Error computation
        e(i) = sum(xor(x,x_hat));
    end
    BER_MIMO_Simulation(j) = sum(e)/(I*t);
end
semilogy(SNR_dB, BER_MIMO_Simulation)
xlabel('SNR (dB)'); ylabel('BER'); grid on;
legend ( 'MIMO Simulation')
title('BER for Multi-Antenna System');
ylim([10^-7 10])
