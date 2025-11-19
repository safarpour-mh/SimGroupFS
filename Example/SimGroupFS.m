function selected_features = SimGroupFS(X, Y, epsilon)
% SimGroupFS: چارچوب انتخاب ویژگی SimGroup-FS
%
% ورودی‌ها:
% X: ماتریس داده [n_samples x n_features]
% Y: بردار هدف [n_samples x 1]
% epsilon: آستانه شباهت برای ساخت نمودار افزونگی
%
% خروجی:
% selected_features: ایندکس ویژگی‌های انتخاب شده

    [n, m] = size(X);

    % --- مرحله 1: محاسبه ماتریس شباهت (کسینوسی) ---
    D = zeros(m, m);
    for i = 1:m
        for j = i+1:m
            % محاسبه فاصله کسینوسی
            cos_sim = (X(:,i)' * X(:,j)) / (norm(X(:,i)) * norm(X(:,j)));
            D(i, j) = 1 - cos_sim;
            D(j, i) = D(i, j); % ماتریس متقارن
        end
    end

    % --- مرحله 2: ساخت نمودار افزونگی ---
    % ایجاد گراف ناهمسان از ماتریس D
    G = graph(D <= epsilon, 'omitselfloops');
    % اطمینان از اینکه گراف بدون لوپ است (گرچه در اینجا D(i,i)=0 است)

    % --- مرحله 3: استخراج گروه‌های افزونگی (مؤلفه‌های متصل) ---
    % محاسبه مؤلفه‌های متصل
    component_ids = conncomp(G);

    % --- مرحله 4: انتخاب نماینده متمایزکننده ---
    selected_features = [];
    for k = 1:max(component_ids)
        % پیدا کردن اندیس ویژگی‌های متعلق به گروه k
        group_indices = find(component_ids == k);

        % محاسبه امتیاز ارتباط (همبستگی اسپیرمن) برای هر ویژگی در گروه
        relevance_scores = zeros(length(group_indices), 1);
        for idx = 1:length(group_indices)
            feat_idx = group_indices(idx);
            % محاسبه همبستگی اسپیرمن (می‌توانید متغیر دیگری نیز استفاده کنید)
            [r, ~] = corr(Y, X(:, feat_idx), 'Type', 'Spearman');
            % اگر corr مقدار NaN برگرداند، مثلاً به دلیل مقادیر یکسان، صفر در نظر بگیرید
            if isnan(r)
                r = 0;
            end
            relevance_scores(idx) = abs(r); % از مقدار مطلق استفاده می‌کنیم
        end

        % پیدا کردن ویژگی با بیشترین امتیاز ارتباط در گروه
        [~, best_local_idx] = max(relevance_scores);
        best_feat_idx = group_indices(best_local_idx);

        % اضافه کردن نماینده گروه به لیست انتخاب شده‌ها
        selected_features = [selected_features, best_feat_idx];
    end

    % چاپ نتایج برای اطلاع
    fprintf('SimGroup-FS finished.\n');
    fprintf('Selected feature indices: ');
    fprintf('%d ', selected_features);
    fprintf('\n');

end