document.addEventListener("DOMContentLoaded", () => {
    // 导航栏联动
    const links = document.querySelectorAll('.nav-links a');
    links.forEach(link => {
        link.addEventListener('click', (e) => {
            links.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
        });
    });

    // 监听哈希改变联动导航
    window.addEventListener('hashchange', () => {
        const hash = window.location.hash;
        if (hash) {
            links.forEach(l => {
                if (l.getAttribute('href') === hash) {
                    links.forEach(ll => ll.classList.remove('active'));
                    l.classList.add('active');
                }
            });
        }
    });

    // 小彩蛋：100% 计数器增长动画
    const svmVal = document.getElementById('val-svm');
    let target = 100;
    let count = 0;
    const interval = setInterval(() => {
        if (count >= target) {
            clearInterval(interval);
            svmVal.innerText = "100%";
        } else {
            count += 3;
            if(count > 100) count = 100;
            svmVal.innerText = count + "%";
        }
    }, 30);
});

// 图片加载失败降级处理（确保不会留空白）
function handleImageError(image) {
    console.log("Image failed to load:", image.src);
    image.src = "https://via.placeholder.com/600x400/121824/00ff88?text=图片尚未生成，请运行 run.bat";
}
