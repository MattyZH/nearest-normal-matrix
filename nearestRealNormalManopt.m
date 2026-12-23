function [N,Q,info] = nearestRealNormalManopt(A,options)
% Approximate the nearest real normal matrix using Manopt trust regions.
% use_precon: true (default) or false.

    if nargin < 2 || isempty(options), options = struct(); end
    if ~isfield(options,'init_guess'), options.init_guess = 'schur'; end
    if ~isfield(options,'tolgradnorm'), options.tolgradnorm = 1e-6; end
    if ~isfield(options,'verbosity'), options.verbosity = 0; end
    if ~isfield(options,'use_precon'), options.use_precon = true; end

    init_guess = options.init_guess;
    use_precon = options.use_precon;
    options = rmfield(options,{'init_guess','use_precon'});

    n = size(A,1);
    if ~isreal(A) || size(A,2) ~= n || n == 0
        error('A must be a nonempty real square matrix.');
    end
    A = double(A);

    I = eye(n);
    if n == 1
        N = A;
        Q = I;
        info = struct('iter',0,'cost',0,'gradnorm',0,'time',0, ...
            'hess_evals',0,'precon_evals',0);
        return;
    end

    scale = norm(A,'fro');
    if scale == 0, scale = 1; end
    A = A/scale;

    % Fixed pairs (1,2), (3,4), ...; the last index is unpaired if n is odd.
    i = (1:2:n-1).';
    j = i+1;
    diagidx = (1:n).';
    up = sub2ind([n,n],i,j);
    lo = sub2ind([n,n],j,i);

    % Manopt stores tangent vectors as skew-symmetric Omegas, not Q*Omega.
    M = rotationsfactory(n);
    % M.retr = @cayley;
    % M.retr2 = @cayley;
    M.retr = @polarRetr;
    M.retr2 = @polarRetr;

    switch lower(init_guess)
        case 'schur'
            [Q0,T] = schur(A,'real');

            % Group the 2-by-2 real Schur blocks first, preserving each pair.
            % A column permutation suffices; triangularity is not needed.
            starts = find(diag(T,-1) ~= 0);
            pairs = reshape([starts.'; (starts+1).'],1,[]);
            singletons = true(1,n);
            singletons(pairs) = false;
            Q0 = Q0(:,[pairs,find(singletons)]);

            % The other component of O(n) gives the same attainable N.
            if det(Q0) < 0
                Q0(:,end) = -Q0(:,end);
            end
        case 'random'
            Q0 = M.rand();
        case 'eye'
            Q0 = I;
        otherwise
            error('Unknown initialization method.');
    end

    problem.M = M;
    problem.cost = @cost;
    problem.grad = @grad;
    problem.hess = @hess;
    if use_precon
        problem.precon = @nnm_precon;
    end

    hess_evals = 0;
    precon_evals = 0;
    [Q,~,info] = trustregions(problem,Q0,options);
    info(end).hess_evals = hess_evals;
    info(end).precon_evals = precon_evals;
    if use_precon && hess_evals > 0 && precon_evals == 0
        warning('NNM:PreconUnused','Manopt did not call the supplied preconditioner.');
    end

    % Reconstruct a real normal matrix with the final active branches.
    B = Q'*(A*Q);
    D = project(B,selectBlocks(B));
    N = scale*((Q*D)*Q');

    function active = selectBlocks(B)
        % True: equal diagonal entries and opposite off-diagonal entries.
        % False: two real eigenvalues (diagonal block). Ties use false.
        d = diag(B);
        active = abs(d(i)-d(j)) < abs(B(up)-B(lo));
    end

    function D = project(Y,active)
        % Pi_{B}(Y): linear orthogonal projection with B's active branches.
        % Sparse storage gives O(n^2) products with a dense matrix.
        d = diag(Y);
        p = i(active);
        q = j(active);
        a = (d(p)+d(q))/2;
        b = (Y(up(active))-Y(lo(active)))/2;
        d(p) = a;
        d(q) = a;
        D = sparse([diagidx;p;q],[diagidx;q;p],[d;b;-b],n,n);
    end

    function store = prepare(X,store)
        if ~isfield(store,'B')
            store.B = X'*(A*X);
            store.active = selectBlocks(store.B);
            store.D = project(store.B,store.active);
        end
    end

    function store = prepareGrad(X,store)
        store = prepare(X,store);
        if ~isfield(store,'G')
            B = store.B;
            D = store.D;
            % 2*skew([B', B-D]) = 2*skew([D, B']).
            T = D*B'-B'*D;
            store.G = T-T';
        end
    end

    function [f,store] = cost(X,store)
        store = prepare(X,store);
        if ~isfield(store,'f')
            S = store.B-store.D;
            store.f = norm(S,'fro')^2;
        end
        f = store.f;
    end

    function [g,store] = grad(X,store)
        store = prepareGrad(X,store);
        g = store.G;
    end

    function [H,store] = hess(X,O,store)
        hess_evals = hess_evals+1;
        store = prepareGrad(X,store);
        B = store.B;
        D = store.D;

        K = B*O-O*B;                    % Differential of B.
        E = project(K,store.active);    % Hold the active branches fixed.
        T = (D*K'-K'*D)+(E*B'-B'*E);
        W = O*store.G;
        H = T-T'+(W-W')/2;
    end

    function [V,store] = nnm_precon(X,U,store)
        % Approximate Hessian inverse using D = Pi(B).
        % L_D(O) = [D',[D,O]]. We invert L_D + shift*Id,
        % up to a positive scalar, using elementwise spectral gaps.
        precon_evals = precon_evals+1;
        store = prepare(X,store);

        if ~isfield(store,'pcmode')
            a = full(diag(store.D));
            da2 = (a-a.').^2;

            if ~any(store.active)
                % All-real eigenvalues: scalar gap preconditioner.
                avg = mean(da2(:));
                if avg == 0
                    store.pcmode = 0;       % Identity.
                else
                    [f,store] = cost(X,store);
                    shift = max(f/n,1e-8*avg);
                    store.pcweight = (avg+shift)./(da2+shift);
                    store.pcmode = 1;
                end
            else
                % For an active pair (p,q), D(p,q)=b, D(q,p)=-b.
                % partner interchanges the two coordinates of each pair
                % and leaves the real eigenvalue coordinates unchanged.
                p = i(store.active);
                q = j(store.active);
                b = zeros(n,1);
                b(p) = full(store.D(up(store.active)));
                b(q) = -b(p);
                partner = diagidx;
                partner(p) = q;
                partner(q) = p;

                % The symmetric and antisymmetric parts under the
                % simultaneous partner permutation diagonalize L_D.
                gap1 = da2+(b-b.').^2;
                gap2 = da2+(b+b.').^2;
                avg = (mean(gap1(:))+mean(gap2(:)))/2;
                if avg == 0
                    store.pcmode = 0;
                else
                    [f,store] = cost(X,store);
                    shift = max(f/n,1e-8*avg);
                    store.pcweight1 = (avg+shift)./(gap1+shift);
                    store.pcweight2 = (avg+shift)./(gap2+shift);
                    store.partner = partner;

                    % Internal rotations of active complex blocks are
                    % locally redundant directions. Use weight one there,
                    % as for the phase directions of the complex solver.
                    store.pcweight2(up(store.active)) = 1;
                    store.pcweight2(lo(store.active)) = 1;
                    store.pcmode = 2;
                end
            end
        end

        switch store.pcmode
            case 0
                V = U;
            case 1
                V = store.pcweight.*U;
            case 2
                partner = store.partner;
                W = U(partner,partner);
                V = (store.pcweight1.*(U+W) + ...
                     store.pcweight2.*(U-W))/2;
        end
    end

    function Y = cayley(X,O,t)
        if nargin < 3, t = 1; end
        Y = 2*(X/(I-(t/2)*O))-X;
    end
    function Z = polarRetr(Q,O,t)
        if nargin < 3, t = 1; end
        [U,~,V] = svd(Q + t*(Q*O),'econ');
        Z = U*V';
    end
end
