function data = nnm_generate_data(input_sizes, batch_size, ...
                                     noise_ratio, mode, nilpotent)
%GENERATE_NORMAL_DATA Generate data for the nearest normal matrix problem.
%
% Inputs:
%   input_sizes - Array of positive integer matrix sizes.
%   batch_size  - Number of matrices per size.
%   noise_ratio - Non-negative relative noise level.
%   mode        - 'real' or 'complex'.
%   nilpotent   - Optional logical flag (default: false).
%
% Output:
%   data{i}     - Array of size n-by-n-by-batch_size,
%                 where n = input_sizes(i).
%
% If nilpotent is true, noise_ratio is ignored. Otherwise:
%   noise_ratio >= 1: independent Gaussian matrices.
%   noise_ratio < 1 : perturbed normal matrices with prescribed noise norm.

    if nargin < 5
        nilpotent = false;
    end

    is_complex = strcmp(mode, 'complex');

    data = cell(size(input_sizes));

    for i = 1:numel(input_sizes)

        n = input_sizes(i);

        if is_complex
            X = complex(zeros(n, n, batch_size));
        else
            X = zeros(n, n, batch_size);
        end

        if nilpotent
            J = zeros(n);
            J(1:n-1, 2:n) = eye(n-1);
            s = logspace(0, 1, n);
        end

        for j = 1:batch_size

            if nilpotent

                % Random similarity matrix with cond(V) = 10 (n >= 2).
                Q1 = random_unitary(n, is_complex);
                Q2 = random_unitary(n, is_complex);

                V = (Q1 .* s) * Q2';

                % Similarity transformation of a Jordan block.
                X(:,:,j) = (V * J) / V;

            elseif noise_ratio >= 1

                % Gaussian random matrix.
                X(:,:,j) = gaussian(n, n, is_complex);

            else

                % Random normal matrix.
                U = random_unitary(n, is_complex);
                d = gaussian(n, 1, is_complex);

                N = U' * (d .* U);

                % Add Gaussian perturbation of prescribed Frobenius norm.
                if noise_ratio > 0
                    E = gaussian(n, n, is_complex);
                    E = E * (noise_ratio * norm(d) / norm(E, 'fro'));
                    N = N + E;
                end

                X(:,:,j) = N;

            end
        end

        data{i} = X;
    end
end


function A = gaussian(m, n, is_complex)
% Standard real or complex Gaussian random matrix.

    A = randn(m, n);

    if is_complex
        A = (A + 1i * randn(m, n)) / sqrt(2);
    end
end


function Q = random_unitary(n, is_complex)
% Haar-distributed orthogonal or unitary matrix.

    [Q, R] = qr(gaussian(n, n, is_complex));

    d = diag(R);
    Q = Q .* (d ./ abs(d)).';
end
