% --- ایجاد داده مثال ---
clc;
clear;
rng(42); % برای تولید قابل تکرار
n = 10; % تعداد نمونه‌ها
m = 10; % تعداد ویژگی‌ها

% تولید داده تصادفی
X = rand(n, m)

% ایجاد یک الگوی ساده در داده برای نشان دادن کارایی
% ویژگی 1 و 2 شبیه هم هستند
X(:, 2) = X(:, 1) + 0.1 * randn(n, 1);
% ویژگی 3 و 4 شبیه هم هستند
X(:, 4) = X(:, 3) + 0.1 * randn(n, 1);
% ویژگی 5 و 6 شبیه هم هستند
X(:, 6) = X(:, 5) + 0.1 * randn(n, 1);

% تولید بردار هدف Y که با ویژگی 2 و 4 مرتبط است
Y = (X(:, 2) > 0.5) + (X(:, 4) > 0.5)
Y = Y > 0; % تبدیل به باینری
Y = double(Y);

% --- اجرای SimGroupFS ---
epsilon = 0.2; % آستانه شباهت
selected_features = SimGroupFS(X, Y, epsilon);

% --- نمایش نتیجه ---
fprintf('Final selected features based on SimGroupFS: ');
fprintf('%d ', selected_features);
fprintf('\n');