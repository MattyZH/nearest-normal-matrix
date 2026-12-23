function [N,Q,info] = nearestRealNormalManopt_adaptive(A,options)

    if nargin < 2 || isempty(options), options = struct(); end
    if ~isfield(options,'init_guess'), options.init_guess = 'schur'; end
    if ~isfield(options,'tolgradnorm'), options.tolgradnorm = 1e-6; end
    if ~isfield(options,'verbosity'), options.verbosity = 0; end
    if ~isfield(options,'use_precon'), options.use_precon = true; end

    if ~isfield(options,'max_repair_passes'), options.max_repair_passes = 5; end
    if ~isfield(options,'repair_tol'), options.repair_tol = 1e-10; end
    if ~isfield(options,'exact_pairing_limit'), options.exact_pairing_limit = 16; end
    if ~isfield(options,'max_pair_swaps'), options.max_pair_swaps = 2*size(A,1); end

    init_guess = options.init_guess;
    use_precon = options.use_precon;
    max_repair_passes = options.max_repair_passes;
    repair_tol = options.repair_tol;
    exact_pairing_limit = options.exact_pairing_limit;
    max_pair_swaps = options.max_pair_swaps;
    validateattributes(max_repair_passes,{'numeric'},{'scalar','integer','nonnegative','finite'});
    validateattributes(repair_tol,{'numeric'},{'scalar','positive','finite'});
    validateattributes(exact_pairing_limit,{'numeric'},{'scalar','integer','>=',0,'<=',20});
    validateattributes(max_pair_swaps,{'numeric'},{'scalar','integer','nonnegative','finite'});
    options = rmfield(options,{'init_guess','use_precon','max_repair_passes', ...
        'repair_tol','exact_pairing_limit','max_pair_swaps'});

    n = size(A,1);
    if ~isreal(A) || size(A,2) ~= n || n == 0
        error('A must be a nonempty real square matrix.');
    end
    A = double(A);
    total_timer = tic;

    I = eye(n);
    if n == 1
        N = A;
        Q = I;
        info = struct('iter',0,'cost',0,'gradnorm',0,'time',0, ...
            'hess_evals',0,'precon_evals',0,'repair_count',0, ...
            'phase_count',0,'pairing_history',struct([]));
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
    M.retr = @cayley;
    M.retr2 = @cayley;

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
    info = struct([]);
    pairing_history = struct('cost_before',{},'cost_after_permutation',{}, ...
        'cost_after_optimization',{},'matching_gain',{},'permutation',{}, ...
        'matching_method',{});
    repair_count = 0;
    total_iter = 0;

    % Every accepted re-pairing reduces the normalized squared objective.
    % There are at most max_repair_passes + 1 trust-region solves.
    for phase = 1:max_repair_passes+1
        B0 = Q0'*(A*Q0);
        D0 = project(B0,selectBlocks(B0));
        f0 = norm(B0-D0,'fro')^2;
        phase_start = toc(total_timer);

        [Q,~,phase_info] = trustregions(problem,Q0,options);
        B = Q'*(A*Q);
        D = project(B,selectBlocks(B));
        f = norm(B-D,'fro')^2;

        % Guard against an unexpected nonmonotone or nonfinite optimizer
        % return: keep the valid phase starting point rather than worsen it.
        fallback = ~isfinite(f) || f > f0;
        if fallback
            Q = Q0;
            B = B0;
            D = D0;
            f = f0;
            [G0,~] = grad(Q,struct());
            phase_info(end).gradnorm = norm(G0,'fro');
        end
        phase_info(end).cost = f;

        for z = 1:numel(phase_info)
            phase_info(z).iter = phase_info(z).iter + total_iter;
            phase_info(z).time = phase_info(z).time + phase_start;
            phase_info(z).phase = phase;
            phase_info(z).phase_fallback = false;
        end
        phase_info(end).phase_fallback = fallback;
        total_iter = phase_info(end).iter;
        if isempty(info)
            info = phase_info(:);
        else
            info = [info; phase_info(:)]; %#ok<AGROW>
        end

        if repair_count > 0
            pairing_history(repair_count).cost_after_optimization = f;
        end
        if repair_count >= max_repair_passes
            break
        end

        % Search for a better matching at fixed Q using only B = Q'*A*Q.
        [perm,gain,matching_method] = adaptiveMatching(B, ...
            exact_pairing_limit,max_pair_swaps,repair_tol);
        if gain <= repair_tol
            break
        end

        % A permutation changes the basis vectors, not their span.
        % Keep the permuted Q in SO(n) by flipping one sign if necessary.
        Qtrial = Q(:,perm);
        Btrial = B(perm,perm);
        if mod(nnz(triu(perm(:)>perm,1)),2) == 1
            Qtrial(:,end) = -Qtrial(:,end);
            Btrial(:,end) = -Btrial(:,end);
            Btrial(end,:) = -Btrial(end,:);
        end

        Dtrial = project(Btrial,selectBlocks(Btrial));
        ftrial = norm(Btrial-Dtrial,'fro')^2;

        % Verify the predicted matching decrease in the actual objective.
        if ~isfinite(ftrial) || f-ftrial <= repair_tol
            break
        end
        repair_count = repair_count+1;
        pairing_history(repair_count) = struct('cost_before',f, ...
            'cost_after_permutation',ftrial,'cost_after_optimization',NaN, ...
            'matching_gain',gain,'permutation',perm, ...
            'matching_method',matching_method);
        Q0 = Qtrial;
    end

    info(end).hess_evals = hess_evals;
    info(end).precon_evals = precon_evals;
    info(end).repair_count = repair_count;
    info(end).phase_count = phase;
    info(end).pairing_history = pairing_history;
    if use_precon && hess_evals > 0 && precon_evals == 0
        warning('NNM:PreconUnused','Manopt did not call the supplied preconditioner.');
    end

    % Reconstruct the final real normal matrix in the original scale.
    N = scale*((Q*D)*Q');
    info(end).time = toc(total_timer);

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
end

function [perm,gain,method] = adaptiveMatching(B,exact_limit,max_swaps,tol)
% Reduction of column re-pairing to a maximum-weight perfect matching.
% Positive weight = decrease from replacing two diagonal entries by
% their best real normal 2-by-2 block. Zero weight permits real singles.

    n = size(B,1);
    d = diag(B);
    W = max(((B-B.').^2-(d-d.').^2)/2,0);
    W(1:n+1:end) = 0;
    if mod(n,2)
        W(n+1,n+1) = 0;  % Dummy, paired with the unpaired real coordinate.
    end
    m = size(W,1);
    current = reshape(1:m,2,[]).';
    current_weight = matchingWeight(W,current);

    if m <= exact_limit
        pairs = exactMatching(W);
        method = 'exact';
    else
        % Start from both the incumbent and a different greedy matching;
        % improve each by exchanging endpoints of two distinct pairs.
        p1 = improveMatching(W,current,max_swaps,tol);
        p2 = improveMatching(W,greedyMatching(W),max_swaps,tol);
        if matchingWeight(W,p2) > matchingWeight(W,p1)
            pairs = p2;
        else
            pairs = p1;
        end
        method = 'greedy+2-exchange';
    end

    gain = matchingWeight(W,pairs)-current_weight;
    if gain <= tol
        perm = 1:n;
        return
    end

    if m > n
        % Move the dummy's partner to the last real coordinate.
        r = find(any(pairs == m,2),1);
        pair = pairs(r,:);
        pairs(r,:) = [];
        perm = [reshape(pairs.',1,[]), pair(pair ~= m)];
    else
        perm = reshape(pairs.',1,[]);
    end
end

function weight = matchingWeight(W,pairs)
    weight = sum(W(sub2ind(size(W),pairs(:,1),pairs(:,2))));
end

function pairs = exactMatching(W)
% Bitmask dynamic programming for small EVEN matrices.
% State = set of unmatched vertices. Pair its first vertex with every
% other vertex, and solve the remaining subproblem recursively.

    m = size(W,1);
    nstates = 2^m;
    best = nan(nstates,1);
    partner = zeros(nstates,1,'uint8');
    best(1) = 0;  % Empty matching.
    mask = uint32(nstates-1);
    solve(mask);

    pairs = zeros(m/2,2);
    for r = 1:m/2
        u = find(bitget(mask,1:m),1);
        vtx = double(partner(double(mask)+1));
        pairs(r,:) = [u,vtx];
        mask = bitset(bitset(mask,u,0),vtx,0);
    end

    function v = solve(state)
        idx = double(state)+1;
        if ~isnan(best(idx))
            v = best(idx);
            return
        end
        available = find(bitget(state,1:m));
        a = available(1);
        rest = bitset(state,a,0);
        v = -Inf;
        for b = reshape(available(2:end),1,[])
            val = W(a,b)+solve(bitset(rest,b,0));
            if val > v
                v = val;
                partner(idx) = uint8(b);
            end
        end
        best(idx) = v;
    end
end

function pairs = greedyMatching(W)
% Complete a greedy matching in descending order of nonnegative weights.

    m = size(W,1);
    [a,b] = find(triu(true(m),1));
    weights = W(sub2ind(size(W),a,b));
    [~,order] = sort(weights,'descend');
    free = true(m,1);
    pairs = zeros(m/2,2);
    r = 0;
    for k = reshape(order,1,[])
        if free(a(k)) && free(b(k))
            r = r+1;
            pairs(r,:) = [a(k),b(k)];
            free([a(k),b(k)]) = false;
            if r == m/2, break; end
        end
    end
end

function pairs = improveMatching(W,pairs,max_swaps,tol)
% Best-improving 2-pair exchange, considering both possible reconnections.
% Includes singleton exchanges automatically through the dummy vertex.

    q = size(pairs,1);
    if q <= 1, return; end
    mask = triu(true(q),1);
    for k = 1:max_swaps
        a = pairs(:,1);
        b = pairs(:,2);
        w = W(sub2ind(size(W),a,b));
        old = w+w.';
        gain1 = W(a,a)+W(b,b)-old;  % (a_i,a_j), (b_i,b_j)
        gain2 = W(a,b)+W(b,a)-old;  % (a_i,b_j), (b_i,a_j)
        gain1(~mask) = -Inf;
        gain2(~mask) = -Inf;
        [v1,k1] = max(gain1(:));
        [v2,k2] = max(gain2(:));

        if max(v1,v2) <= tol
            break
        end
        if v1 >= v2
            [i,j] = ind2sub([q,q],k1);
            pairs(i,:) = [a(i),a(j)];
            pairs(j,:) = [b(i),b(j)];
        else
            [i,j] = ind2sub([q,q],k2);
            pairs(i,:) = [a(i),b(j)];
            pairs(j,:) = [b(i),a(j)];
        end
    end
end
