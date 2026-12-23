function [N,Q,info] = nearestNormalManopt_flag_precon(A,options)
% Approximate a nearest complex normal matrix on U(n)/U(1)^n using Manopt.
% Points: unitary representatives Q of flags. Tangent vectors: horizontal
% skew-Hermitian matrices O with diag(O)=0, representing Q*O.
% Follows Noferini and Zhukov, Section 2 (Corollary 2.12).
% use_precon: true (default) or false.
% Counts the actual Hessian and preconditioner calls.

    if nargin < 2 || isempty(options), options = struct(); end
    if ~isfield(options,'init_guess'), options.init_guess = 'schur'; end
    if ~isfield(options,'tolgradnorm'), options.tolgradnorm = 1e-6; end
    if ~isfield(options,'verbosity'), options.verbosity = 0; end
    if ~isfield(options,'use_precon'), options.use_precon = true; end

    init_guess = options.init_guess;
    use_precon = options.use_precon;
    options = rmfield(options,{'init_guess','use_precon'});

    n = size(A,1);
    I = eye(n,'like',A);
    if n == 1
        N = A;
        Q = I;
        info = struct('iter',0,'cost',0,'gradnorm',0,'time',0, ...
            'hess_evals',0,'precon_evals',0);
        return
    end
    idx = 1:n+1:n*n;

    scale = norm(A,'fro');
    if scale == 0, scale = 1; end
    A = A/scale;

    M = complexFlagFactory(n);
    M.retr = @cayley;
    M.retr2 = @cayley;

    switch lower(init_guess)
        case 'schur'
            [Q0,~] = schur(A,'complex');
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

    lambda = scale*sum(conj(Q).*(A*Q),1);
    N = (Q.*lambda)*Q';

    function store = prepare(X,store)
        if ~isfield(store,'B')
            store.B = X'*(A*X);
        end
    end

    function store = prepareGrad(X,store)
        store = prepare(X,store);
        if ~isfield(store,'G')
            d = diag(store.B);
            store.BH = store.B';
            store.delta = d.'-d;
            T = store.BH.*store.delta;
            store.G = T'-T;
            store.G(idx) = 0;
        end
    end

    function [f,store] = cost(X,store)
        store = prepare(X,store);
        S = store.B;
        S(idx) = 0;
        f = norm(S,'fro')^2;
    end

    function [g,store] = grad(X,store)
        store = prepareGrad(X,store);
        g = store.G;
    end

    function [H,store] = hess(X,O,store)
        hess_evals = hess_evals+1;
        store = prepareGrad(X,store);
        B = store.B;
        K = B*O-O*B;
        k = diag(K);
        T = K'.*store.delta + store.BH.*(k.'-k);
        W = O*store.G-2*T;
        H = (W-W')/2;
        H(idx) = 0;    
    end

    function [V,store] = nnm_precon(X,U,store)
        precon_evals = precon_evals+1;
        store = prepareGrad(X,store);
        if ~isfield(store,'pcweight')
            gap2 = abs(store.delta).^2;
            avg = mean(gap2(:));
            if avg == 0
                store.pcweight = ones(n,'like',gap2);
            else
                S = store.B;
                S(idx) = 0;
                shift = max(norm(S,'fro')^2/n,1e-8*avg);
                store.pcweight = (avg+shift)./(gap2+shift);
                store.pcweight(idx) = 0;  
            end
        end
        V = store.pcweight.*U;
        V(idx) = 0;
    end

    function Y = cayley(X,O,t)
        if nargin < 3, t = 1; end
        Y = 2*(X/(I-(t/2)*O))-X;
    end
end

function M = complexFlagFactory(n)
    base = unitaryfactory(n);
    idx = 1:n+1:n*n;
    upper = find(triu(true(n),1));
    half = numel(upper);

    M.name = @() sprintf('Complex complete flag U(%d)/U(1)^%d',n,n);
    M.dim = @() n*(n-1);
    M.inner = base.inner;
    M.norm = base.norm;
    M.typicaldist = base.typicaldist; 
    M.lincomb = base.lincomb;
    M.zerovec = base.zerovec;
    M.rand = base.rand;
    M.hash = base.hash;

    M.proj = @(X,Z) horizontal(X'*Z);
    M.tangent = @(X,O) horizontal(O);
    M.egrad2rgrad = M.proj;
    M.ehess2rhess = @(X,g,h,O) horizontal(base.ehess2rhess(X,g,h,O));
    M.tangent2ambient = @(X,O) X*O;
    M.tangent2ambient_is_identity = false;

    M.exp = base.exp;
    M.randvec = @randomvec;

    M.transp = @transport;
    M.isotransp = M.transp;

    M.vec = @(X,O) sqrt(2)*[real(O(upper));imag(O(upper))];
    M.mat = @unvectorize;
    M.vecmatareisometries = @() true;

    function H = horizontal(Z)
        H = (Z-Z')/2;
        H(idx) = 0;
    end

    function O = randomvec(X)
        O = horizontal(base.randvec(X));
        O = O/norm(O,'fro');
    end

    function V = transport(X,Y,O)
        c = sum(conj(X).*Y,1);
        phase = ones(1,n,'like',c);
        nz = abs(c) > 0;
        phase(nz) = c(nz)./abs(c(nz));
        V = conj(phase(:)).*O.*phase;
        V = horizontal(V);
    end

    function O = unvectorize(~,v)
        O = complex(zeros(n,'like',v));
        O(upper) = (v(1:half)+1i*v(half+1:end))/sqrt(2);
        O = O-O';
    end
end
