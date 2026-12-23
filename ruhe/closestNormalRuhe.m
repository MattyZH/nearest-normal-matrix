
function [N, info] = closestNormalRuhe(A, tol, maxSweeps)
%CLOSESTNORMALRUHE Closest normal matrix using Ruhe's Algorithm J.
%
% [N,info] = closestNormalRuhe(A)
% [N,info] = closestNormalRuhe(A,tol,maxSweeps)
%
% A         : square real or complex matrix
% tol       : relative convergence tolerance (default 1e-6)
% maxSweeps : maximum number of sweeps (default 10000)
%
% N         : normal matrix candidate
% info      : convergence and numerical diagnostics
%
% Reference:
% A. Ruhe, Closest normal matrix finally found!,
% BIT 27 (1987), 585-598.

    if nargin < 2 || isempty(tol)
        tol = 1e-6;
    end

    if nargin < 3 || isempty(maxSweeps)
        maxSweeps = 10000;
    end

    % Validate input.
    if ~isnumeric(A) || ~ismatrix(A) || size(A,1) ~= size(A,2)
        error('A must be a square numeric matrix.');
    end

    if any(~isfinite(A(:)))
        error('A must contain finite entries.');
    end

    if ~isscalar(tol) || ~isfinite(tol) || tol <= 0
        error('tol must be positive and finite.');
    end

    if ~isscalar(maxSweeps) || maxSweeps < 1 || ...
            maxSweeps ~= floor(maxSweeps)
        error('maxSweeps must be a positive integer.');
    end

    A = complex(double(A));

    n = size(A,1);
    B = A;
    U = eye(n);

    scale = norm(A,'fro');

    % Trivial cases.
    if n == 1 || scale == 0
        N = A;
        info.converged = true;
        info.sweeps = 0;
        info.distance = 0;
        info.normalityResidual = 0;
        info.maxPivotResidual = 0;
        info.offdiagResidual = 0;
        info.U = U;
        info.transformedMatrix = B;
        info.status = 'Trivial case.';
        return;
    end

    % Avoid unnecessary iterations for an already normal matrix.
    if norm(A'*A-A*A','fro') <= 100*eps*scale^2

        N = A;

        info.converged = true;
        info.sweeps = 0;
        info.distance = 0;
        info.normalityResidual = ...
            norm(A'*A-A*A','fro')/scale^2;
        info.maxPivotResidual = 0;
        info.offdiagResidual = 0;
        info.U = U;
        info.transformedMatrix = B;
        info.status = 'Input is already normal.';

        return;
    end

    converged = false;
    maxH = Inf;

    % Ignore pivots below the floating-point noise level.
    roundoff = 10*eps*scale;

    %==============================================================
    % Algorithm J: cyclic Jacobi sweeps.
    %==============================================================

    for sweep = 1:maxSweeps

        maxH = 0;

        for j = 1:n-1

            for k = j+1:n

                ajj = B(j,j);
                akk = B(k,k);

                ajk = B(j,k);
                akj = B(k,j);

                %--------------------------------------------------
                % Step 2: shift and phase.
                %--------------------------------------------------

                m = (ajj+akk)/2;

                detBlock = (ajj-m)*(akk-m)-ajk*akj;

                theta = 0.5*angle(-detBlock);

                %--------------------------------------------------
                % Step 3: rotation parameters.
                %--------------------------------------------------

                h = exp(-1i*theta)*ajk ...
                    + exp(1i*theta)*conj(akj);

                absH = abs(h);

                maxH = max(maxH,absH);

                if absH <= roundoff
                    continue;
                end

                denom = real(exp(-1i*theta)*(ajj-akk));

                phi = 0.5*atan2(absH,denom);

                alpha = angle(h);

                c = cos(phi);
                s = sin(phi);

                ep = exp(1i*alpha);
                em = exp(-1i*alpha);

                %--------------------------------------------------
                % Step 4: B <- R'*B*R.
                %
                % Update columns first, then rows.
                %--------------------------------------------------

                % Right multiplication: B <- B*R.
                cj = B(:,j);
                ck = B(:,k);

                B(:,j) = c*cj + em*s*ck;
                B(:,k) = -ep*s*cj + c*ck;

                % Left multiplication: B <- R'*B.
                rj = B(j,:);
                rk = B(k,:);

                B(j,:) = c*rj + ep*s*rk;
                B(k,:) = -em*s*rj + c*rk;

                % Accumulate U <- U*R.
                zj = U(:,j);
                zk = U(:,k);

                U(:,j) = c*zj + em*s*zk;
                U(:,k) = -ep*s*zj + c*zk;

            end
        end

        if maxH <= tol*scale
            converged = true;
            break;
        end

    end

    %==============================================================
    % Construct the normal matrix.
    %==============================================================

    N = U*diag(diag(B))*U';

    %==============================================================
    % Diagnostics.
    %==============================================================

    info.converged = converged;
    info.sweeps = sweep;

    info.distance = norm(A-N,'fro');

    info.maxPivotResidual = maxH/scale;

    info.offdiagResidual = ...
        norm(B-diag(diag(B)),'fro')/scale;

    info.normalityResidual = ...
        norm(N'*N-N*N','fro')/max(norm(N,'fro')^2,realmin);

    info.unitarityResidual = norm(U'*U-eye(n),'fro');

    info.U = U;
    info.transformedMatrix = B;

    % Check the sufficient condition in Theorem 3.
    [spread, hermitianResidual, Y] = obesityInfo(B);

    info.obesitySpread = spread;
    info.obesityHermitianResidual = hermitianResidual;
    info.obesityMatrix = Y;

    info.theorem3ConditionSatisfied = ...
        converged && ...
        hermitianResidual < max(100*tol,1e-10) && ...
        spread < 1;

    if ~converged

        info.status = 'Maximum number of sweeps reached.';

    elseif info.theorem3ConditionSatisfied

        info.status = ...
            'Converged; Ruhe Theorem 3 condition satisfied.';

    else

        info.status = ...
            ['Converged to an AH matrix; Theorem 3 is ' ...
             'inconclusive. Check Theorem 4.'];

    end

end


%==============================================================
% Compute the obesity matrix and its spectral spread.
%==============================================================

function [spread, hermitianResidual, Y] = obesityInfo(B)

    n = size(B,1);
    Y = zeros(n);

    scale = max(norm(B,'fro'),realmin);
    threshold = 100*eps*scale;

    for j = 1:n-1

        for k = j+1:n

            den = B(k,k)-B(j,j);

            if abs(den) > threshold

                Y(j,k) = B(j,k)/den;
                Y(k,j) = B(k,j)/(-den);

            elseif max(abs([B(j,k),B(k,j)])) > threshold

                spread = Inf;
                hermitianResidual = Inf;
                return;

            end

        end
    end

    hermitianResidual = ...
        norm(Y-Y','fro')/max(norm(Y,'fro'),realmin);

    Yh = (Y+Y')/2;

    lambda = eig(Yh);

    spread = max(real(lambda))-min(real(lambda));

end
