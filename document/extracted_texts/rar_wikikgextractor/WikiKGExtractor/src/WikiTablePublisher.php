<?php

namespace MediaWiki\Extension\WikiKGExtractor;

use ContentHandler;
use MediaWiki\CommentStore\CommentStoreComment;
use MediaWiki\MediaWikiServices;
use MediaWiki\Revision\SlotRecord;
use RuntimeException;
use Title;

/**
 * Publishes the generated table into the selected species page.
 * Only the block between the markers is replaced on later runs.
 */
class WikiTablePublisher {
    private const START_MARKER = '<!-- WIKIKG:COMPARISON_TABLE:START -->';
    private const END_MARKER = '<!-- WIKIKG:COMPARISON_TABLE:END -->';

    /** @var MediaWikiServices */
    private $services;

    /** @var mixed */
    private $user;

    /** @var int[] */
    private $namespaces;

    public function __construct(
        MediaWikiServices $services,
        $user,
        array $namespaces = [ 0 ]
    ) {
        $this->services = $services;
        $this->user = $user;
        $this->namespaces = array_values( array_unique( array_map(
            'intval',
            $namespaces ?: [ 0 ]
        ) ) );
    }

    /**
     * @return array{title:string,url:string,created:bool}
     */
    public function publish( $targetPageName, $tableWikitext ) {
        $targetPageName = trim( (string)$targetPageName );
        $tableWikitext = trim( (string)$tableWikitext );

        if ( $targetPageName === '' ) {
            throw new RuntimeException( 'Chưa nhập tên trang loài.' );
        }
        if ( $tableWikitext === '' ) {
            throw new RuntimeException( 'Bảng MediaWiki đang rỗng.' );
        }

        $title = Title::newFromText( $targetPageName, NS_MAIN );
        if ( !$title ) {
            throw new RuntimeException( 'Tên trang loài không hợp lệ.' );
        }
        if ( !in_array( $title->getNamespace(), $this->namespaces, true ) ) {
            throw new RuntimeException(
                'Trang loài không thuộc namespace được phép.'
            );
        }

        $permissionManager = $this->services->getPermissionManager();
        if ( !$permissionManager->userCan( 'edit', $this->user, $title ) ) {
            throw new RuntimeException(
                'Bạn không có quyền sửa trang “' . $title->getPrefixedText() . '”.'
            );
        }

        $wikiPage = $this->services
            ->getWikiPageFactory()
            ->newFromTitle( $title );
        $wasExisting = $wikiPage->exists();

        if ( !$wasExisting
            && !$permissionManager->userCan( 'createpage', $this->user, $title )
        ) {
            throw new RuntimeException(
                'Bạn không có quyền tạo trang Wiki.'
            );
        }

        $oldText = $this->readCurrentText( $title );
        $newText = $this->mergeTableBlock( $oldText, $tableWikitext );
        $content = ContentHandler::makeContent(
            $newText,
            $title,
            CONTENT_MODEL_WIKITEXT
        );

        $updater = $wikiPage->newPageUpdater( $this->user );
        $updater->setContent( SlotRecord::MAIN, $content );
        $updater->saveRevision(
            CommentStoreComment::newUnsavedComment(
                'Cập nhật bảng so sánh giống bằng Trích xuất Wiki'
            ),
            $wasExisting ? EDIT_UPDATE : EDIT_NEW
        );

        if ( !$updater->wasSuccessful() ) {
            throw new RuntimeException(
                'MediaWiki không lưu được bảng vào trang loài.'
            );
        }

        return [
            'title' => $title->getPrefixedText(),
            'url' => $title->getFullURL(),
            'created' => !$wasExisting
        ];
    }

    private function readCurrentText( Title $title ) {
        $revision = $this->services
            ->getRevisionLookup()
            ->getRevisionByTitle( $title );
        if ( !$revision ) {
            return '';
        }

        $content = $revision->getContent( SlotRecord::MAIN );
        if ( !$content ) {
            return '';
        }
        if ( !method_exists( $content, 'getText' ) ) {
            throw new RuntimeException(
                'Trang loài không sử dụng mô hình nội dung dạng wikitext.'
            );
        }

        $text = $content->getText();
        return is_string( $text ) ? $text : '';
    }

    private function mergeTableBlock( $oldText, $tableWikitext ) {
        $block = self::START_MARKER . "\n"
            . trim( $tableWikitext ) . "\n"
            . self::END_MARKER;

        $pattern = '~' . preg_quote( self::START_MARKER, '~' )
            . '.*?'
            . preg_quote( self::END_MARKER, '~' ) . '~s';

        if ( preg_match( $pattern, (string)$oldText ) ) {
            return (string)preg_replace( $pattern, $block, (string)$oldText, 1 );
        }

        // Tương thích với bảng đã tạo ở phiên bản 1.6.
        $oldPattern = '~<!-- WIKIKG:RICE_TABLE:START -->.*?'
            . '<!-- WIKIKG:RICE_TABLE:END -->~s';
        if ( preg_match( $oldPattern, (string)$oldText ) ) {
            return (string)preg_replace(
                $oldPattern,
                $block,
                (string)$oldText,
                1
            );
        }

        $oldText = rtrim( (string)$oldText );
        return $oldText === ''
            ? $block . "\n"
            : $oldText . "\n\n" . $block . "\n";
    }
}
