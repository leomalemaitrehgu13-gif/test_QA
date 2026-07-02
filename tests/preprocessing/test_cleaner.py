from src.preprocessing.cleaner import clean_text

def test_clean_text():
    input_text = """
    Trường Đại học Kỹ thuật – Công nghệ Cần Thơ
    Khoa Công nghệ Thông tin
    Trí tuệ nhân tạo
    
    Đây là bài học số 1.
    Trang 15
    
    Chào mừng đến với môn học.   
    """
    expected = "Đây là bài học số 1.\nChào mừng đến với môn học."
    assert clean_text(input_text) == expected
